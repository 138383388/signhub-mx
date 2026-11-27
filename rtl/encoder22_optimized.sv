`timescale 1ns / 1ps

// ============================================================================
// encoder_11
//
// Paper-oriented two-stage HUB-MXFP4 activation encoder
//
// Architecture
// ------------
// Stage 1 : Max -> Scale -> Normalize candidate generation
//   1. abs + leading-one detection for 32 mantissas
//   2. metric[p] = MSB(abs(mant_in[p])) + scale_w[p] - E8M0_BIAS
//   3. balanced 32-way metric maximum tree
//   4. shared output E8M0 scale generation
//   5. shared metric_ref = actual_scale - scale_a + 8;
//      delta[p] = metric_ref - metric[p]
//   6. directly extract only the two bits below each leading one
//   7. generate:
//        same-sign candidate : {E2,M1,M2}
//        mixed-sign candidate: {sign,E2,M1}
//      No 18-bit barrel shifter and no G/R/S rounding logic.
//
// Stage 2 : Sign mode -> Top-1 -> MUX -> Pack
//   1. four independent 8-element sign detectors
//   2. four balanced 8-way Top-1 trees over stored {E2,M1}
//   3. select same-sign or mixed-sign candidate
//   4. place Top-1 extra M2 into metadata
//   5. register encoded data, metadata and scale
//
// Latency
// -------
// valid_in at cycle C0
// Stage-1 registers at C1
// encoded outputs / valid_out at C2
// Throughput remains one 32-element block per cycle.
//
// Numerical contract
// ------------------
// real_in[p]
//   = mant_in[p] * 2^-6
//     * 2^(scale_a - E8M0_BIAS)
//     * 2^(scale_w[p] - E8M0_BIAS)
//
// scale_a, scale_w and encoded_scale are UNSIGNED E8M0 biased codes.
//
// Output metadata
// ---------------
// 00 : quantized subgroup is all nonnegative, payload is E2M2
// 01 : quantized subgroup is all nonpositive, payload is E2M2
// 10 : mixed signs, payload is S1E2M1, Top-1 extra M2 = 0
// 11 : mixed signs, payload is S1E2M1, Top-1 extra M2 = 1
//
// Important implementation point
// ------------------------------
// The previous implementation normalized each lane with an 18-bit variable
// shifter. This version exploits:
//
//   metric_ref = actual_scale - scale_a + 8
//   delta[p]  = metric_ref - metric[p]
//
// delta directly determines the output exponent field. Only the first and
// second bits below the leading one are selected, reducing normalization to
// two 1-bit dynamic selectors per lane.
// ============================================================================

module encoder_1122_2 #(
    parameter int N            = 32,
    parameter int IN_W         = 18,
    parameter int OUT_W        = 4,
    parameter int SCALE_W      = 8,
    parameter int SUB_N        = 8,
    parameter int NUM_SUBGROUP = N / SUB_N,
    parameter int E8M0_BIAS    = 127
) (
    input  logic clk,
    input  logic rst_n,
    input  logic valid_in,

    input  logic signed [IN_W-1:0] mant_in [0:N-1],

    // Unsigned E8M0 biased codes
    input  logic [SCALE_W-1:0] scale_a,
    input  logic [SCALE_W-1:0] scale_w [0:N-1],

    output logic [OUT_W-1:0]   encoded_out  [0:N-1],
    output logic [1:0]         encoded_mata [0:NUM_SUBGROUP-1],
    output logic [SCALE_W-1:0] encoded_scale,
    output logic               valid_out
);

    localparam int EXP_W = 10;

    // Smallest signed 10-bit number, used to exclude exact zero from max tree.
    localparam logic signed [EXP_W-1:0] METRIC_MIN =
        {1'b1, {(EXP_W-1){1'b0}}};

    // ========================================================================
    // Helper functions
    // ========================================================================

    function automatic logic [IN_W-1:0] abs_signed(
        input logic signed [IN_W-1:0] value
    );
        begin
            if (value[IN_W-1])
                abs_signed = (~value) + {{(IN_W-1){1'b0}}, 1'b1};
            else
                abs_signed = value;
        end
    endfunction

    // floor(log2(value)); zero returns zero and is handled separately.
    function automatic logic [4:0] find_msb(
        input logic [IN_W-1:0] value
    );
        logic found;
        begin
            find_msb = 5'd0;
            found    = 1'b0;

            for (int b = IN_W-1; b >= 0; b = b - 1) begin
                if ((!found) && value[b]) begin
                    find_msb = b;
                    found    = 1'b1;
                end
            end
        end
    endfunction

    // Select magnitude[msb-1]. Out-of-range positions return zero.
    // This synthesizes as a one-bit selector rather than an IN_W-bit shifter.
    function automatic logic bit_below_msb_1(
        input logic [IN_W-1:0] value,
        input logic [4:0]       msb
    );
        integer index;
        begin
            if (msb >= 5'd1) begin
                index = msb - 1;
                bit_below_msb_1 = value[index];
            end
            else begin
                bit_below_msb_1 = 1'b0;
            end
        end
    endfunction

    // Select magnitude[msb-2]. Out-of-range positions return zero.
    function automatic logic bit_below_msb_2(
        input logic [IN_W-1:0] value,
        input logic [4:0]       msb
    );
        integer index;
        begin
            if (msb >= 5'd2) begin
                index = msb - 2;
                bit_below_msb_2 = value[index];
            end
            else begin
                bit_below_msb_2 = 1'b0;
            end
        end
    endfunction

    // ========================================================================
    // Stage 1 combinational:
    // Abs -> LOD -> Metric -> balanced 32-way maximum
    // ========================================================================

    logic [IN_W-1:0] abs_s0       [0:N-1];
    logic [4:0]      msb_s0       [0:N-1];
    logic            nonzero_s0   [0:N-1];
    logic            sign_s0      [0:N-1];
    logic            frac1_s0     [0:N-1];
    logic            frac2_s0     [0:N-1];

    logic signed [EXP_W-1:0] metric_s0 [0:N-1];

    logic signed [EXP_W-1:0] max_l1 [0:15];
    logic signed [EXP_W-1:0] max_l2 [0:7];
    logic signed [EXP_W-1:0] max_l3 [0:3];
    logic signed [EXP_W-1:0] max_l4 [0:1];
    logic signed [EXP_W-1:0] max_metric_s0;

    logic [N-1:0] nonzero_vector_s0;
    logic         any_nonzero_s0;

    always_comb begin
        for (int p = 0; p < N; p = p + 1) begin
            sign_s0[p]    = mant_in[p][IN_W-1];
            abs_s0[p]     = abs_signed(mant_in[p]);
            nonzero_s0[p] = |abs_s0[p];
            msb_s0[p]     = find_msb(abs_s0[p]);

            frac1_s0[p] =
                bit_below_msb_1(abs_s0[p], msb_s0[p]);

            frac2_s0[p] =
                bit_below_msb_2(abs_s0[p], msb_s0[p]);

            nonzero_vector_s0[p] = nonzero_s0[p];

            if (nonzero_s0[p]) begin
                // metric = mantissa MSB position + real weight-scale exponent
                metric_s0[p] =
                    $signed({1'b0, scale_w[p]})
                    + $signed({5'b00000, msb_s0[p]})
                    - 10'sd127;
            end
            else begin
                metric_s0[p] = METRIC_MIN;
            end
        end

        // Balanced 32 -> 16 -> 8 -> 4 -> 2 -> 1 maximum tree.
        for (int i = 0; i < 16; i = i + 1) begin
            max_l1[i] =
                (metric_s0[2*i] >= metric_s0[2*i+1])
                ? metric_s0[2*i]
                : metric_s0[2*i+1];
        end

        for (int i = 0; i < 8; i = i + 1) begin
            max_l2[i] =
                (max_l1[2*i] >= max_l1[2*i+1])
                ? max_l1[2*i]
                : max_l1[2*i+1];
        end

        for (int i = 0; i < 4; i = i + 1) begin
            max_l3[i] =
                (max_l2[2*i] >= max_l2[2*i+1])
                ? max_l2[2*i]
                : max_l2[2*i+1];
        end

        for (int i = 0; i < 2; i = i + 1) begin
            max_l4[i] =
                (max_l3[2*i] >= max_l3[2*i+1])
                ? max_l3[2*i]
                : max_l3[2*i+1];
        end

        max_metric_s0 =
            (max_l4[0] >= max_l4[1])
            ? max_l4[0]
            : max_l4[1];

        any_nonzero_s0 = |nonzero_vector_s0;
    end

    // ========================================================================
    // Stage 1 combinational:
    // Scale generation + direct normalized candidate generation
    //
    // max_real_msb
    //   = (scale_a - 127) + max_metric - 6
    //
    // output_exp
    //   = max_real_msb - 2
    //
    // ideal_scale = output_exp + 127 = scale_a + max_metric - 8
    // actual_scale = clamp(ideal_scale, 0, 254)
    //
    // For each nonzero lane p, the original corrected delta is:
    //   delta[p] = max_metric - metric[p] + actual_scale - ideal_scale
    // Substituting ideal_scale cancels max_metric:
    //   metric_ref = actual_scale - scale_a + 8 (shared by all 32 lanes)
    //   delta[p]   = metric_ref - metric[p]
    // This keeps the scale-clamp correction without per-lane extra ADD/SUB.
    //
    // delta determines where this lane's leading one appears in Q3.3:
    //   delta=0 -> q[5] -> E2=11
    //   delta=1 -> q[4] -> E2=10
    //   delta=2 -> q[3] -> E2=01
    //   delta=3 -> q[2] -> E2=00, M1=1
    //   delta=4 -> q[1] -> E2=00, M1=0, M2=1
    //   delta>=5 -> payload zero
    //   delta<0  -> saturated maximum payload (unchanged from original)
    // ========================================================================

    logic signed [EXP_W:0] scale_code_ideal_s0;
    logic [SCALE_W-1:0]    scale_next_s0;

    logic signed [EXP_W:0] metric_ref_s0;
    logic signed [EXP_W:0] delta_s0 [0:N-1];

    logic [3:0] same_candidate_s0  [0:N-1];
    logic [3:0] mixed_candidate_s0 [0:N-1];
    logic       quant_nonzero_s0   [0:N-1];

    always_comb begin
        if (!any_nonzero_s0) begin
            scale_code_ideal_s0 = E8M0_BIAS;
            scale_next_s0       = E8M0_BIAS[SCALE_W-1:0];
        end
        else begin
            scale_code_ideal_s0 =
                $signed({3'b000, scale_a})
                + $signed({
                    max_metric_s0[EXP_W-1],
                    max_metric_s0
                })
                - 11'sd8;

            // 8'hFF is reserved.
            if (scale_code_ideal_s0 < 0)
                scale_next_s0 = '0;
            else if (scale_code_ideal_s0 > 11'sd254)
                scale_next_s0 = 8'd254;
            else
                scale_next_s0 =
                    scale_code_ideal_s0[SCALE_W-1:0];
        end

        // One block-wide reference, evaluated once outside the lane loop.
        // Use signed 11-bit operands (default SCALE_W=8, EXP_W=10).
        metric_ref_s0 =
            $signed({3'b000, scale_next_s0})
            - $signed({3'b000, scale_a})
            + 11'sd8;

        for (int p = 0; p < N; p = p + 1) begin
            logic [1:0] e2;
            logic       m1;
            logic       m2;

            delta_s0[p]            = 11'sd511;
            e2                     = 2'b00;
            m1                     = 1'b0;
            m2                     = 1'b0;
            quant_nonzero_s0[p]    = 1'b0;
            same_candidate_s0[p]   = 4'b0000;
            mixed_candidate_s0[p]  = 4'b0000;

            if (nonzero_s0[p]) begin
                // One subtraction per lane; the shared reference already
                // accounts for the ACTUAL clamped E8M0 scale.
                delta_s0[p] =
                    metric_ref_s0
                    - $signed({
                        metric_s0[p][EXP_W-1],
                        metric_s0[p]
                    });

                if (delta_s0[p] < 0) begin
                    // Scale overflow: saturate the explicit payload.
                    e2 = 2'b11; m1 = 1'b1; m2 = 1'b1;
                    quant_nonzero_s0[p] = 1'b1;
                end
                else case (delta_s0[p])
                    11'sd0: begin
                        // Normalized range [4,8)
                        e2  = 2'b11;
                        m1  = frac1_s0[p];
                        m2  = frac2_s0[p];
                        quant_nonzero_s0[p] = 1'b1;
                    end

                    11'sd1: begin
                        // Normalized range [2,4)
                        e2  = 2'b10;
                        m1  = frac1_s0[p];
                        m2  = frac2_s0[p];
                        quant_nonzero_s0[p] = 1'b1;
                    end

                    11'sd2: begin
                        // Normalized range [1,2)
                        e2  = 2'b01;
                        m1  = frac1_s0[p];
                        m2  = frac2_s0[p];
                        quant_nonzero_s0[p] = 1'b1;
                    end

                    11'sd3: begin
                        // Subnormal Q3.3 range [0.5,1)
                        e2  = 2'b00;
                        m1  = 1'b1;
                        m2  = frac1_s0[p];
                        quant_nonzero_s0[p] = 1'b1;
                    end

                    11'sd4: begin
                        // Subnormal Q3.3 range [0.25,0.5)
                        e2  = 2'b00;
                        m1  = 1'b0;
                        m2  = 1'b1;
                        quant_nonzero_s0[p] = 1'b1;
                    end

                    default: begin
                        // Smaller values are flushed to payload zero.
                        e2  = 2'b00;
                        m1  = 1'b0;
                        m2  = 1'b0;
                        quant_nonzero_s0[p] = 1'b0;
                    end
                endcase

                if (quant_nonzero_s0[p]) begin
                    // Same-sign mode stores {E2,M1,M2}.
                    same_candidate_s0[p] = {e2, m1, m2};

                    // Mixed-sign mode stores {sign,E2,M1}.
                    mixed_candidate_s0[p] = {
                        sign_s0[p],
                        e2,
                        m1
                    };
                end
            end
        end
    end

    // ========================================================================
    // Stage 1 pipeline registers
    // ========================================================================

    logic valid_s1;

    logic [3:0] same_candidate_s1  [0:N-1];
    logic [3:0] mixed_candidate_s1 [0:N-1];
    logic       quant_nonzero_s1   [0:N-1];
    logic [SCALE_W-1:0] scale_s1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_s1 <= 1'b0;
            scale_s1 <= E8M0_BIAS[SCALE_W-1:0];

            for (int p = 0; p < N; p = p + 1) begin
                same_candidate_s1[p]  <= 4'b0000;
                mixed_candidate_s1[p] <= 4'b0000;
                quant_nonzero_s1[p]   <= 1'b0;
            end
        end
        else begin
            valid_s1 <= valid_in;

            if (valid_in) begin
                scale_s1 <= scale_next_s0;

                for (int p = 0; p < N; p = p + 1) begin
                    same_candidate_s1[p]  <= same_candidate_s0[p];
                    mixed_candidate_s1[p] <= mixed_candidate_s0[p];
                    quant_nonzero_s1[p]   <= quant_nonzero_s0[p];
                end
            end
        end
    end

    // ========================================================================
    // Stage 2 combinational:
    // Sign detection + balanced Top-1 tree + candidate MUX + metadata packing
    // ========================================================================

    logic has_positive_s2 [0:NUM_SUBGROUP-1];
    logic has_negative_s2 [0:NUM_SUBGROUP-1];

    logic [2:0] top_l1_code [0:NUM_SUBGROUP-1][0:3];
    logic [2:0] top_l1_idx  [0:NUM_SUBGROUP-1][0:3];

    logic [2:0] top_l2_code [0:NUM_SUBGROUP-1][0:1];
    logic [2:0] top_l2_idx  [0:NUM_SUBGROUP-1][0:1];

    logic [2:0] top_code_s2 [0:NUM_SUBGROUP-1];
    logic [2:0] top_idx_s2  [0:NUM_SUBGROUP-1];

    logic [OUT_W-1:0] encoded_next_s2 [0:N-1];
    logic [1:0]       mata_next_s2    [0:NUM_SUBGROUP-1];

    always_comb begin
        for (int p = 0; p < N; p = p + 1)
            encoded_next_s2[p] = 4'b0000;

        for (int g = 0; g < NUM_SUBGROUP; g = g + 1) begin
            has_positive_s2[g] = 1'b0;
            has_negative_s2[g] = 1'b0;
            mata_next_s2[g]    = 2'b00;

            // Quantized sign statistics.
            for (int j = 0; j < SUB_N; j = j + 1) begin
                int idx;
                idx = g*SUB_N + j;

                if (quant_nonzero_s1[idx]) begin
                    if (mixed_candidate_s1[idx][3])
                        has_negative_s2[g] = 1'b1;
                    else
                        has_positive_s2[g] = 1'b1;
                end
            end

            // ---------------------------------------------------------------
            // Balanced 8-way Top-1 over the STORED {E2,M1}.
            // '>=' selects the left/lower index on ties.
            // ---------------------------------------------------------------

            for (int j = 0; j < 4; j = j + 1) begin
                int left_idx;
                int right_idx;

                left_idx  = g*SUB_N + 2*j;
                right_idx = left_idx + 1;

                if (mixed_candidate_s1[left_idx][2:0]
                    >= mixed_candidate_s1[right_idx][2:0]) begin

                    top_l1_code[g][j] =
                        mixed_candidate_s1[left_idx][2:0];
                    top_l1_idx[g][j] = 2*j;
                end
                else begin
                    top_l1_code[g][j] =
                        mixed_candidate_s1[right_idx][2:0];
                    top_l1_idx[g][j] = 2*j + 1;
                end
            end

            for (int j = 0; j < 2; j = j + 1) begin
                if (top_l1_code[g][2*j]
                    >= top_l1_code[g][2*j+1]) begin

                    top_l2_code[g][j] = top_l1_code[g][2*j];
                    top_l2_idx[g][j]  = top_l1_idx[g][2*j];
                end
                else begin
                    top_l2_code[g][j] = top_l1_code[g][2*j+1];
                    top_l2_idx[g][j]  = top_l1_idx[g][2*j+1];
                end
            end

            if (top_l2_code[g][0] >= top_l2_code[g][1]) begin
                top_code_s2[g] = top_l2_code[g][0];
                top_idx_s2[g]  = top_l2_idx[g][0];
            end
            else begin
                top_code_s2[g] = top_l2_code[g][1];
                top_idx_s2[g]  = top_l2_idx[g][1];
            end

            // ---------------------------------------------------------------
            // Candidate selection and metadata packing.
            // ---------------------------------------------------------------

            if (!has_negative_s2[g]) begin
                // All nonnegative, including all-zero.
                mata_next_s2[g] = 2'b00;

                for (int j = 0; j < SUB_N; j = j + 1)
                    encoded_next_s2[g*SUB_N+j] =
                        same_candidate_s1[g*SUB_N+j];
            end
            else if (!has_positive_s2[g]) begin
                // All nonpositive and at least one negative.
                mata_next_s2[g] = 2'b01;

                for (int j = 0; j < SUB_N; j = j + 1)
                    encoded_next_s2[g*SUB_N+j] =
                        same_candidate_s1[g*SUB_N+j];
            end
            else begin
                // Mixed signs.
                //
                // same_candidate_s1[idx][0] is the candidate M2 bit, so the
                // Top-1 MUX only selects one bit.
                mata_next_s2[g] = {
                    1'b1,
                    same_candidate_s1[
                        g*SUB_N + top_idx_s2[g]
                    ][0]
                };

                for (int j = 0; j < SUB_N; j = j + 1)
                    encoded_next_s2[g*SUB_N+j] =
                        mixed_candidate_s1[g*SUB_N+j];
            end
        end
    end

    // ========================================================================
    // Stage 2 output registers
    // ========================================================================

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            encoded_scale <= E8M0_BIAS[SCALE_W-1:0];
            valid_out     <= 1'b0;

            for (int p = 0; p < N; p = p + 1)
                encoded_out[p] <= 4'b0000;

            for (int g = 0; g < NUM_SUBGROUP; g = g + 1)
                encoded_mata[g] <= 2'b00;
        end
        else begin
            valid_out <= valid_s1;

            if (valid_s1) begin
                encoded_scale <= scale_s1;

                for (int p = 0; p < N; p = p + 1)
                    encoded_out[p] <= encoded_next_s2[p];

                for (int g = 0; g < NUM_SUBGROUP; g = g + 1)
                    encoded_mata[g] <= mata_next_s2[g];
            end
        end
    end


endmodule

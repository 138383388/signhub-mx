`timescale 1ns / 1ps

// ============================================================================
// PE_33
//
// 功能：
// 1. 接收已经解码完成的一组32元素共享激活；
// 2. 将该组激活广播给32个PE_tile2222；
// 3. 每个PE Tile接收自己独立的32元素权重；
// 4. 并行产生32个32元素点积结果。
//
// 注意：
// 1. 本模块不负责激活解码；
// 2. 本模块不负责权重延迟；
// 3. 本模块不负责大块尺度处理；
// 4. 本模块不负责最终编码；
// 5. 权重必须已经在valid_in对应周期与解码激活对齐。
// ============================================================================

module PE_33 #(
    parameter int N            = 32,
    parameter int NUM_PE       = 32,
    parameter int SUB_N        = 8,
    parameter int NUM_SUBGROUP = N / SUB_N
) (
    input  logic clk,
    input  logic rst_n,
    input  logic valid_in,

    // ------------------------------------------------------------------------
    // 已经解码完成的共享激活
    // ------------------------------------------------------------------------
    input logic [3:0] a_men  [0:N-1],
    input logic [1:0] a_exp  [0:N-1],
    input logic       a_sign [0:N-1],

    // ------------------------------------------------------------------------
    // 32份独立权重
    //
    // 注意：这里的权重必须已经与解码激活在时序上对齐。
    // ------------------------------------------------------------------------
    input logic [3:0] w      [0:NUM_PE-1][0:N-1],
    input logic [1:0] mata_w [0:NUM_PE-1][0:NUM_SUBGROUP-1],

    // ------------------------------------------------------------------------
    // 32个并行点积结果
    //
    // 当前mantissa尚未乘激活、权重的大块E8M0尺度。
    // ------------------------------------------------------------------------
    output logic signed [17:0] dot32_mant [0:NUM_PE-1],
    output logic               valid_out
);

    logic [NUM_PE-1:0] valid_tile;

    // -------------------------------------------------------------
    // PE_33-only operand isolation for the power ablation.
    // When valid_in=0, the operand buses feeding the PE arithmetic
    // are forced to zero, so input changes do not toggle the
    // downstream combinational multiplier / adder trees.
    // When valid_in=1, the original operands pass through unchanged.
    // No extra registers or pipeline stages are introduced.
    // -------------------------------------------------------------
    logic [3:0] a_men_iso  [0:N-1];
    logic [1:0] a_exp_iso  [0:N-1];
    logic       a_sign_iso [0:N-1];
    logic [3:0] w_iso      [0:NUM_PE-1][0:N-1];
    logic [1:0] mata_w_iso [0:NUM_PE-1][0:NUM_SUBGROUP-1];

    genvar i, g;
    generate
        for (i = 0; i < N; i = i + 1) begin : GEN_ISOLATE_ACT
            assign a_men_iso[i]  = valid_in ? a_men[i]  : 4'b0000;
            assign a_exp_iso[i]  = valid_in ? a_exp[i]  : 2'b00;
            assign a_sign_iso[i] = valid_in ? a_sign[i] : 1'b0;
        end
    endgenerate

    genvar p;
    generate
        for (p = 0; p < NUM_PE; p = p + 1) begin : GEN_ISOLATE_WEIGHT
            for (i = 0; i < N; i = i + 1) begin : GEN_LANE
                assign w_iso[p][i] = valid_in ? w[p][i] : 4'b0000;
            end
            for (g = 0; g < NUM_SUBGROUP; g = g + 1) begin : GEN_META
                assign mata_w_iso[p][g] = valid_in ? mata_w[p][g] : 2'b00;
            end
        end
    endgenerate



    generate
        for (p = 0; p < NUM_PE; p = p + 1) begin : GEN_PE_TILE

            PE_tile2222 #(
                .N(N)
            ) u_pe_tile2222 (
                .clk        (clk),
                .rst_n      (rst_n),

                .valid      (valid_in),
                .valid_pe32 (valid_tile[p]),

                // 32个PE共享同一组解码激活
                .a_men      (a_men_iso),
                .a_exp      (a_exp_iso),
                .a_sign     (a_sign_iso),

                // 每个PE使用自己独立的权重
                .w          (w_iso[p]),
                .mata_w     (mata_w_iso[p]),

                .dot32_mant (dot32_mant[p])
            );

        end
    endgenerate

    // 所有PE采用同一个valid_in，流水结构相同，因此取第0个PE即可。
    assign valid_out = valid_tile[0];


endmodule
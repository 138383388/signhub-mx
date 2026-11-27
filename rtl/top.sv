`timescale 1ns / 1ps

// ============================================================================
// MX_PE_ARRAY_TOP
//
// 数据通路：
// activation_decoder32
//          ↓
//         PE_33
//          ↓
//       array_encoder
//
// 说明：
// 1. valid_a控制激活进入解码器；
// 2. valid_w必须与解码器输出valid_dec对齐；
// 3. 不在这里寄存全部4096 bit权重；
// 4. 权重由SRAM在激活解码完成时直接提供；
// 5. array_encoder接口需要根据实际编码器修改。
// ============================================================================

module MX_PE_ARRAY_TOP #(
    parameter int N            = 32,
    parameter int NUM_PE       = 32,
    parameter int SUB_N        = 8,
    parameter int NUM_SUBGROUP = N / SUB_N,
    parameter int SCALE_W      = 8,
    parameter int OUT_W        = 4
) (
    input logic clk,
    input logic rst_n,

    // ------------------------------------------------------------------------
    // 激活输入
    // ------------------------------------------------------------------------
    input logic valid_a,

    input logic [3:0] a_encoded [0:N-1],
    input logic [1:0] mata_a    [0:NUM_SUBGROUP-1],

    // 激活大块E8M0尺度
    input logic  [SCALE_W-1:0] scale_a,

    // ------------------------------------------------------------------------
    // 权重输入
    //
    // 权重应在activation_decoder32输出有效时到达。
    // ------------------------------------------------------------------------
    input logic valid_w,

    input logic [3:0] w      [0:NUM_PE-1][0:N-1],
    input logic [1:0] mata_w [0:NUM_PE-1][0:NUM_SUBGROUP-1],

    // 每个PE可以具有独立的权重大块尺度
    input logic  [SCALE_W-1:0] scale_w [0:NUM_PE-1],

    // ------------------------------------------------------------------------
    // 编码输出
    //
    // 以下接口按照通用形式给出，需要与实际encoder接口对应。
    // ------------------------------------------------------------------------
    output logic [OUT_W-1:0] encoded_out [0:NUM_PE-1],
    // Required to decode common-sign and mixed-sign HUB activations.
    output logic [1:0] encoded_mata [0:NUM_PE/SUB_N-1],
    output logic  [SCALE_W-1:0] encoded_scale,
    output logic valid_out
);

    // ========================================================================
    // 第一级：32元素激活解码
    // ========================================================================

    logic [3:0] a_men_dec  [0:N-1];
    logic [1:0] a_exp_dec  [0:N-1];
    logic       a_sign_dec [0:N-1];

    logic valid_dec;

    activation_decoder32 #(
        .N            (N),
        .SUB_N        (SUB_N),
        .NUM_SUBGROUP (NUM_SUBGROUP)
    ) u_activation_decoder32 (
        .clk       (clk),
        .rst_n     (rst_n),
        .valid_in  (valid_a),

        .a_encoded (a_encoded),
        .mata_a    (mata_a),

        .a_men     (a_men_dec),
        .a_exp     (a_exp_dec),
        .a_sign    (a_sign_dec),

        .valid_out (valid_dec)
    );

    // ========================================================================
    // 激活尺度延迟一级
    //
    // 解码后的激活比原始激活晚一拍，因此激活尺度也延迟一拍。
    // 这里只需要寄存8 bit左右，而不是寄存整组权重。
    // ========================================================================

    logic  [SCALE_W-1:0] scale_a_dec;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            scale_a_dec <= '0;
        end
        else if (valid_a) begin
            scale_a_dec <= scale_a;
        end
    end

    // 激活解码结果和权重必须同时有效
    logic valid_pe_in;

    assign valid_pe_in = valid_dec & valid_w;

    // ========================================================================
    // 第二级：32个PE并行点积
    // ========================================================================

    logic signed [17:0] dot32_mant [0:NUM_PE-1];
    logic               valid_dot32;

    PE_33 #(
        .N            (N),
        .NUM_PE       (NUM_PE),
        .SUB_N        (SUB_N),
        .NUM_SUBGROUP (NUM_SUBGROUP)
    ) u_pe_33 (
        .clk        (clk),
        .rst_n      (rst_n),
        .valid_in   (valid_pe_in),

        .a_men      (a_men_dec),
        .a_exp      (a_exp_dec),
        .a_sign     (a_sign_dec),

        .w          (w),
        .mata_w     (mata_w),

        .dot32_mant (dot32_mant),
        .valid_out  (valid_dot32)
    );

    // ========================================================================
    // 尺度延迟
    //
    // PE_tile2222在valid_pe_in对应时钟沿寄存点积结果。
    // 因此激活尺度和权重尺度也在同一时钟沿寄存，供编码器使用。
    // ========================================================================

    logic  [SCALE_W-1:0] scale_a_enc;
    logic  [SCALE_W-1:0] scale_w_enc [0:NUM_PE-1];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            scale_a_enc <= '0;

            for (int p = 0; p < NUM_PE; p++) begin
                scale_w_enc[p] <= '0;
            end
        end
        else if (valid_pe_in) begin
            scale_a_enc <= scale_a_dec;

            for (int p = 0; p < NUM_PE; p++) begin
                scale_w_enc[p] <= scale_w[p];
            end
        end
    end

    // ========================================================================
    // 第三级：输出编码器
    //
    // 注意：
    // dot32_mant[p]的真实尺度为：
    //
    //     dot32_mant[p] × 2^(scale_a_enc + scale_w_enc[p])
    //
    // 因为32个PE的scale_w_enc[p]可能不同，所以编码器必须先进行
    // 指数恢复和对齐，不能直接只比较32个dot32_mant。
    //
    // 下面的array_encoder是推荐接口名称，需要替换成你的实际编码器。
    // ========================================================================

    encoder_1122 #(
        .N        (NUM_PE),
        .IN_W     (18),
        .OUT_W    (OUT_W),
        .SCALE_W  (SCALE_W)
    ) u_array_encoder (
        .clk           (clk),
        .rst_n         (rst_n),
        .valid_in      (valid_dot32),

        .mant_in       (dot32_mant),
        .scale_a       (scale_a_enc),
        .scale_w       (scale_w_enc),

        .encoded_out   (encoded_out),
        .encoded_mata  (encoded_mata),
        .encoded_scale (encoded_scale),
        .valid_out     (valid_out)
    );


endmodule

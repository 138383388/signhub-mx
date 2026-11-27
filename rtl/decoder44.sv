`timescale 1ns / 1ps

// ============================================================================
// activation_decoder32
//
// 功能：
// 1. 输入一个32元素激活大块；
// 2. 将32元素划分为4个8元素子组；
// 3. 例化4个activation_decoder并行解码；
// 4. 输出展平后的32元素解码结果。
//
// 时序：
// 假设activation_decoder内部为一级寄存结构：
// valid_in在第C0拍输入，解码结果和valid_out在第C1拍输出。
// ============================================================================

module activation_decoder32 #(
    parameter int N            = 32,
    parameter int SUB_N        = 8,
    parameter int NUM_SUBGROUP = N / SUB_N
) (
    input  logic clk,
    input  logic rst_n,
    input  logic valid_in,

    // 32元素编码激活
    input  logic [3:0] a_encoded [0:N-1],

    // 每8个元素一组metadata
    input  logic [1:0] mata_a [0:NUM_SUBGROUP-1],

    // 展平后的32元素解码结果
    output logic [3:0] a_men  [0:N-1],
    output logic [1:0] a_exp  [0:N-1],
    output logic       a_sign [0:N-1],

    output logic valid_out
);

    // 每个子解码器产生一个valid
    logic [NUM_SUBGROUP-1:0] valid_sub;

    genvar g;
    genvar j;

    generate
        for (g = 0; g < NUM_SUBGROUP; g = g + 1) begin : GEN_DECODER

            // 当前8元素子组的局部输入
            logic [3:0] a_sub [0:SUB_N-1];

            // 当前8元素子组的局部输出
            logic [3:0] men_sub  [0:SUB_N-1];
            logic [1:0] exp_sub  [0:SUB_N-1];
            logic       sign_sub [0:SUB_N-1];

            // 拆分输入并重新展平输出
            for (j = 0; j < SUB_N; j = j + 1) begin : GEN_LANE
                assign a_sub[j] = a_encoded[g*SUB_N+j];

                assign a_men [g*SUB_N+j] = men_sub[j];
                assign a_exp [g*SUB_N+j] = exp_sub[j];
                assign a_sign[g*SUB_N+j] = sign_sub[j];
            end

            activation_decoder #(
                .N(SUB_N)
            ) u_activation_decoder (
                .clk       (clk),
                .rst_n     (rst_n),
                .valid     (valid_in),
                .valid_dec (valid_sub[g]),

                .a         (a_sub),
                .mata_a    (mata_a[g]),

                .a_sign    (sign_sub),
                .a_exp     (exp_sub),
                .a_men     (men_sub)
            );

        end
    endgenerate

    // 四个decoder具有完全相同的流水时序，因此取第一个即可。
    // 不需要额外构造四输入AND树。
    assign valid_out = valid_sub[0];



endmodule
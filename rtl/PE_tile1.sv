`timescale 1ns / 1ps

module PE_tlie1111 #(
    parameter int N = 8          // 当前加法树固定要求 N=8
) (
    input  logic clk,
    input  logic rst_n,
    
    input logic  valid      ,
    output logic valid_pe11 ,
    // 激活：1.M2.HUB，共4 bit
    input  logic [3:0] a_men  [0:N-1],
    input  logic [1:0] a_exp  [0:N-1],
    input  logic       a_sign [0:N-1],

    // 权重：1.M1.HUB，共3 bit
    input  logic [2:0] w_men  [0:N-1],
    input  logic [1:0] w_exp  [0:N-1],
    input  logic       w_sign [0:N-1],

    input   logic      w_x           ,
    // 8元素子组原始点积：
    // signed 16 bit，数值最低位为 2^-5
    output logic signed [15:0] sg_mant
);

    // -----------------------------------------------------------------
    // 每一路乘积
    // -----------------------------------------------------------------

    // 4 bit × 3 bit = 7 bit
    logic [6:0] part_product [0:N-1];

    // 有效指数范围：
    // a_exp = 0~2
    // w_exp = 0~2
    // 两者相加 = 0~4，需要3 bit
    logic [2:0] part_exp_sum [0:N-1];

    logic part_sign [0:N-1];

    // 7 bit尾数积最多左移4位：
    // 105 << 4 = 1680，需要11 bit无符号幅值
    logic [10:0] product_align [0:N-1];

    // 加入正负号后，需要12 bit二进制补码
    logic signed [11:0] lane_product [0:N-1];

    integer i;

    always_comb begin
        for (i = 0; i < N; i = i + 1) begin

            // 尾数相乘
            part_product[i] = a_men[i] * w_men[i];

            // 乘法指数相加
            // Raw E2=00 is subnormal: its effective exponent is zero,
            // just like E2=01. Do not subtract one from E2=00.
            part_exp_sum[i] =
                ((a_exp[i] == 2'b00) ? 3'd0 : ({1'b0,a_exp[i]} - 3'd1)) +
                ((w_exp[i] == 2'b00) ? 3'd0 : ({1'b0,w_exp[i]} - 3'd1));  ////偏置

            // 乘积符号
            part_sign[i] = a_sign[i] ^ w_sign[i];

            // ---------------------------------------------------------
            // 按乘积指数左移，对齐到统一的最低位2^-5
            //
            // 显式case比直接使用可变移位更容易观察综合结构。
            // ---------------------------------------------------------
            case (part_exp_sum[i])
                3'd0: product_align[i] = {
                    4'b0000,
                    part_product[i]
                };

                3'd1: product_align[i] = {
                    3'b000,
                    part_product[i],
                    1'b0
                };

                3'd2: product_align[i] = {
                    2'b00,
                    part_product[i],
                    2'b00
                };

                3'd3: product_align[i] = {
                    1'b0,
                    part_product[i],
                    3'b000
                };

                3'd4: product_align[i] = {
                    part_product[i],
                    4'b0000
                };

                // a_exp和w_exp已解码为有效指数时，不应到达这里
                default: product_align[i] = 11'd0;
            endcase

            // ---------------------------------------------------------
            // 无符号幅值转换为12 bit带符号乘积
            // 先在最高位补0，再做二进制补码取负。
            // ---------------------------------------------------------
            if (part_sign[i]) begin
                lane_product[i] =
                    -$signed({1'b0, product_align[i]});
            end
            else begin
                lane_product[i] =
                     $signed({1'b0, product_align[i]});
            end
        end
    end

    // -----------------------------------------------------------------
    // 三级平衡加法树
    //
    // 12 bit × 2 -> 13 bit
    // 13 bit × 2 -> 14 bit
    // 14 bit × 2 -> 15 bit
    // -----------------------------------------------------------------

    logic signed [12:0] sum_l1 [0:3];
    logic signed [13:0] sum_l2 [0:1];
    logic signed [14:0] sum_l3;

    always_comb begin
        // 第一级：8路变4路
        // 必须先符号扩展到13 bit，再进行相加，
        // 避免表达式先在12 bit内溢出。
        sum_l1[0] =
            $signed({lane_product[0][11], lane_product[0]}) +
            $signed({lane_product[1][11], lane_product[1]});

        sum_l1[1] =
            $signed({lane_product[2][11], lane_product[2]}) +
            $signed({lane_product[3][11], lane_product[3]});

        sum_l1[2] =
            $signed({lane_product[4][11], lane_product[4]}) +
            $signed({lane_product[5][11], lane_product[5]});

        sum_l1[3] =
            $signed({lane_product[6][11], lane_product[6]}) +
            $signed({lane_product[7][11], lane_product[7]});

        // 第二级：4路变2路
        sum_l2[0] =
            $signed({sum_l1[0][12], sum_l1[0]}) +
            $signed({sum_l1[1][12], sum_l1[1]});

        sum_l2[1] =
            $signed({sum_l1[2][12], sum_l1[2]}) +
            $signed({sum_l1[3][12], sum_l1[3]});

        // 第三级：2路变1路
        sum_l3 =
            $signed({sum_l2[0][13], sum_l2[0]}) +
            $signed({sum_l2[1][13], sum_l2[1]});
    end

    // -----------------------------------------------------------------
    // 输出寄存器
    // -----------------------------------------------------------------

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sg_mant <= 16'sd0;
             valid_pe11 <= 0;
        end
        else begin
            if (valid) begin
           // 无损方案：输出统一改为 LSB=2^-6
    sg_mant <= w_x
         ? {sum_l3[14], sum_l3}  // 0.5X
         : {sum_l3, 1'b0};       // 1X重新编码
            end
         valid_pe11 <= valid ;
        end
    end

endmodule
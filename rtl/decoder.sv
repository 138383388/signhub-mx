`timescale 1ns / 1ps

module activation_decoder #(
    parameter int N = 8
) (
    input  logic clk,
    input  logic rst_n,

    input  logic valid,
    output logic valid_dec,

    // SRAM读出的8个4 bit激活
    input  logic [3:0] a [0:N-1],

    // 激活子组metadata
    //
    // 00：全非负，数据格式E2M2
    // 01：全非正，数据格式E2M2
    // 10：混合符号，Top-1额外尾数位为0
    // 11：混合符号，Top-1额外尾数位为1
    input  logic [1:0] mata_a,

    // 解码后的激活数据
    output logic       a_sign [0:N-1],

    // 原始E2编码，不在Decoder中减偏置
    output logic [1:0] a_exp  [0:N-1],

    // 统一输出为4 bit整数尾数
    // 按照3位小数解释：
    // 实际尾数 = a_men / 8
    output logic [3:0] a_men  [0:N-1]
);

    // =============================================================
    // 混合符号模式下重新寻找Top-1
    //
    // 混合模式中的激活格式：
    // a[i][3]   = sign
    // a[i][2:1] = E2
    // a[i][0]   = M1
    //
    // 比较幅值时忽略符号，只比较{E2,M1}
    // =============================================================

    logic [2:0] top1_idx;
    logic [2:0] max_code;

    always_comb begin
        top1_idx = 3'd0;
        max_code = {
            a[0][2:1],
            a[0][0]
        };

        // mata_a[1]=1表示混合符号模式
        if (mata_a[1]) begin
            for (int i = 1; i < N; i++) begin
                if ({
                        a[i][2:1],
                        a[i][0]
                    } > max_code) begin

                    max_code = {
                        a[i][2:1],
                        a[i][0]
                    };

                    top1_idx = i;
                end
            end
        end
    end

    // =============================================================
    // 激活解码并输出寄存
    // =============================================================

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_dec <= 1'b0;

            for (int i = 0; i < N; i++) begin
                a_sign[i] <= 1'b0;
                a_exp[i]  <= 2'b00;
                a_men[i]  <= 4'b0000;
            end
        end
        else begin
            valid_dec <= valid;

            if (valid) begin
            for (int i = 0; i < N; i++) begin

                case (mata_a)

                    // =================================================
                    // 00：全非负
                    //
                    // SRAM格式：
                    // a[i][3:2] = E2
                    // a[i][1]   = M1
                    // a[i][0]   = M2
                    //
                    // 输出尾数：
                    // {hidden, M1, M2, HUB}
                    // =================================================
                    2'b00: begin
                        // 指数不减偏置，直接输出原始E2
                        a_exp[i] <= a[i][3:2];

                        // 精确零不能补HUB=1
                        if (a[i] == 4'b0000) begin
                            a_sign[i] <= 1'b0;
                            a_men[i]  <= 4'b0000;
                        end
                        else begin
                            a_sign[i] <= 1'b0;

                            a_men[i] <= {
                                |a[i][3:2], // hidden
                                a[i][1],    // M1
                                a[i][0],    // M2
                                1'b1        // HUB
                            };
                        end
                    end

                    // =================================================
                    // 01：全非正
                    //
                    // 数据仍然是E2M2，
                    // 统一负号由metadata恢复。
                    // =================================================
                    2'b01: begin
                        a_exp[i] <= a[i][3:2];

                        // 零值保持为正零，不能补HUB
                        if (a[i] == 4'b0000) begin
                            a_sign[i] <= 1'b0;
                            a_men[i]  <= 4'b0000;
                        end
                        else begin
                            a_sign[i] <= 1'b1;

                            a_men[i] <= {
                                |a[i][3:2], // hidden
                                a[i][1],    // M1
                                a[i][0],    // M2
                                1'b1        // HUB
                            };
                        end
                    end

                    // =================================================
                    // 10/11：混合符号
                    //
                    // SRAM格式：
                    // a[i][3]   = sign
                    // a[i][2:1] = E2
                    // a[i][0]   = M1
                    //
                    // mata_a[0]：
                    // 0 = Top-1额外M2为0
                    // 1 = Top-1额外M2为1
                    // =================================================
                    2'b10,
                    2'b11: begin      ///当 mata_a 等于 2'b10 或者 2'b11 时，都执行同一个 begin ... end 代码块
                        a_exp[i] <= a[i][2:1];

                        // ---------------------------------------------
                        // 当前元素是Top-1
                        //
                        // 输出：
                        // {hidden, M1, 额外M2, HUB}
                        // ---------------------------------------------
                        if (i == top1_idx) begin

                            // Top-1零判断要包括metadata中的额外M2
                            if ((a[i][2:1] == 2'b00) &&
                                (a[i][0]   == 1'b0)  &&
                                (mata_a[0] == 1'b0)) begin

                                a_sign[i] <= 1'b0;
                                a_men[i]  <= 4'b0000;
                            end
                            else begin
                                a_sign[i] <= a[i][3];

                                a_men[i] <= {
                                    |a[i][2:1], // hidden
                                    a[i][0],    // M1
                                    mata_a[0],  // Top-1额外M2
                                    1'b1        // HUB
                                };
                            end
                        end

                        // ---------------------------------------------
                        // 非Top-1普通元素
                        //
                        // 原尾数为：
                        // hidden.M1.HUB
                        //
                        // 为了统一输出成4 bit：
                        // {hidden, M1, HUB, 0}
                        // ---------------------------------------------
                        else begin
                            if ((a[i][2:1] == 2'b00) &&
                                (a[i][0]   == 1'b0)) begin

                                a_sign[i] <= 1'b0;
                                a_men[i]  <= 4'b0000;
                            end
                            else begin
                                a_sign[i] <= a[i][3];

                                a_men[i] <= {
                                    |a[i][2:1], // hidden
                                    a[i][0],    // M1
                                    1'b1,       // HUB
                                    1'b0        // 定点位置对齐
                                };
                            end
                        end
                    end

                    default: begin
                        a_sign[i] <= 1'b0;
                        a_exp[i]  <= 2'b00;
                        a_men[i]  <= 4'b0000;
                    end

                endcase
            end
            end
        end
    end

endmodule
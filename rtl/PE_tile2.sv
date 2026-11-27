`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////


module PE_tile2222 #(
    parameter int N = 32
) (
    input  logic clk,
    input  logic rst_n,
    ///解码器不应该包含这个权重的解码，因为我要数据复用
    ///很多个PE单元使用同一套激活值，然后乘以不同的权重，
    ////所以在PE单元这里，才是权重解码的时候。

    input  logic valid,
    output logic valid_pe32,

    // -------------------------------------------------------------
    // 32个激活输入
    // 每8个元素组成一个子组
    // -------------------------------------------------------------
    input  logic [3:0] a_men  [0:N-1],
    input  logic [1:0] a_exp  [0:N-1],
    input  logic       a_sign [0:N-1],

    // -------------------------------------------------------------
    // 32个权重输入
    // 每8个元素组成一个子组
    // -------------------------------------------------------------
    // SRAM读出的4 bit权重数据
    input  logic [3:0] w [0:N-1],
    // 权重子组metadata
    // 00：1X，普通E2M1
    // 01：1X，HUB-E2M1
    // 10：0.5X，普通E2M1
    // 11：0.5X，HUB-E2M1
    input  logic [1:0] mata_w [0:3] ,
    // 每个8元素权重子组独立拥有一个1X/0.5X标志
   

    // -------------------------------------------------------------
    // 32元素完整点积
    //
    // signed 18 bit
    // 实际值 = dot32_mant × 2^-6
    //
    // 此处尚未乘激活和权重的大块E8M0尺度
    // -------------------------------------------------------------
    output logic signed [17:0] dot32_mant
);
    localparam int NUM_SUBGROUP = 4;
    localparam int SUB_N        = 8;

     logic [2:0] w_men  [0:N-1]   ;
     logic [1:0] w_exp  [0:N-1]   ;
     logic       w_sign [0:N-1]   ;
    // w_x[g] = 0：第g个权重子组使用1X
    // w_x[g] = 1：第g个权重子组使用0.5X
     logic  w_x  [0:NUM_SUBGROUP-1]     ;

always_comb begin

    for (int i = 0; i < 4; i++) begin
        // mata_w[i][1]：
        // 0 = 1X
        // 1 = 0.5X
        w_x[i] = mata_w[i][1];
    end

    for (int j = 0; j < 32; j++) begin

        // 原始E2编码继续传给下面的小模块处理
        w_exp[j] = w[j][2:1];

        // ---------------------------------------------------------
        // 零元素特殊处理
        //
        // E2=00且M1=0时，权重幅值为0。
        // 此时不能因为HUB模式而补1，否则零会变成非零。
        // ---------------------------------------------------------
        if (w[j][2:0] == 3'b000) begin
            w_sign[j] = 1'b0;
            w_men[j]  = 3'b000;
        end
        else begin
            w_sign[j] = w[j][3];

            // w_men = {hidden, M1, HUB}
            //
            // 每8个权重使用对应的metadata：
            // j=0~7   -> mata_w[0]
            // j=8~15  -> mata_w[1]
            // j=16~23 -> mata_w[2]
            // j=24~31 -> mata_w[3]
            w_men[j] = {
                |w[j][2:1],       // hidden bit
                w[j][0],          // M1
                mata_w[j/8][0]    // HUB bit
            };
        end
    end

end




    // -------------------------------------------------------------
    // 将32个输入重新组织成4×8形式
    // 这样更方便连接四个PE子模块
    // -------------------------------------------------------------
    logic [3:0] a_men_sub  [0:NUM_SUBGROUP-1][0:SUB_N-1];
    logic [1:0] a_exp_sub  [0:NUM_SUBGROUP-1][0:SUB_N-1];
    logic       a_sign_sub [0:NUM_SUBGROUP-1][0:SUB_N-1];

    logic [2:0] w_men_sub  [0:NUM_SUBGROUP-1][0:SUB_N-1];
    logic [1:0] w_exp_sub  [0:NUM_SUBGROUP-1][0:SUB_N-1];
    logic       w_sign_sub [0:NUM_SUBGROUP-1][0:SUB_N-1];

    genvar g;
    genvar j;

    generate
        for (g = 0; g < NUM_SUBGROUP; g = g + 1) begin : GEN_INPUT_GROUP
            for (j = 0; j < SUB_N; j = j + 1) begin : GEN_INPUT_LANE

                assign a_men_sub[g][j]  = a_men [g*SUB_N+j];
                assign a_exp_sub[g][j]  = a_exp [g*SUB_N+j];
                assign a_sign_sub[g][j] = a_sign[g*SUB_N+j];

                assign w_men_sub[g][j]  = w_men [g*SUB_N+j];
                assign w_exp_sub[g][j]  = w_exp [g*SUB_N+j];
                assign w_sign_sub[g][j] = w_sign[g*SUB_N+j];

            end
        end
    endgenerate

    // -------------------------------------------------------------
    // 四个8元素PE子块的输出
    //
    // 每个sg_mant_sub：
    // signed 16 bit
    // LSB = 2^-6
    // -------------------------------------------------------------
    logic signed [15:0] sg_mant_sub [0:NUM_SUBGROUP-1];
    logic               valid_sub   [0:NUM_SUBGROUP-1];

    generate
        for (g = 0; g < NUM_SUBGROUP; g = g + 1) begin : GEN_SUBGROUP_PE

            PE_tlie1111 #(
                .N(SUB_N)
            ) u_pe_subgroup (
                .clk       (clk),
                .rst_n     (rst_n),

                .valid     (valid),
                .valid_pe11(valid_sub[g]),

                .a_men     (a_men_sub[g]),
                .a_exp     (a_exp_sub[g]),
                .a_sign    (a_sign_sub[g]),

                .w_men     (w_men_sub[g]),
                .w_exp     (w_exp_sub[g]),
                .w_sign    (w_sign_sub[g]),

                .w_x       (w_x[g]),

                .sg_mant   (sg_mant_sub[g])
            );

        end
    endgenerate

    // -------------------------------------------------------------
    // 四个子组点积的组合加法树
    //
    // 16 bit + 16 bit -> 17 bit
    // 17 bit + 17 bit -> 18 bit
    //
    // 不增加新的寄存器，不增加额外时钟延迟
    // -------------------------------------------------------------
    logic signed [16:0] sum_sub01;
    logic signed [16:0] sum_sub23;

    always_comb begin

        // 子组0 + 子组1
        sum_sub01 =
            $signed({
                sg_mant_sub[0][15],
                sg_mant_sub[0]
            })
            +
            $signed({
                sg_mant_sub[1][15],
                sg_mant_sub[1]
            });

        // 子组2 + 子组3
        sum_sub23 =
            $signed({
                sg_mant_sub[2][15],
                sg_mant_sub[2]
            })
            +
            $signed({
                sg_mant_sub[3][15],
                sg_mant_sub[3]
            });

        // 四个子组完整累加
        dot32_mant =
            $signed({
                sum_sub01[16],
                sum_sub01
            })
            +
            $signed({
                sum_sub23[16],
                sum_sub23
            });

    end

    // -------------------------------------------------------------
    // valid不再打一拍
    //
    // 四个子PE在同一周期接收相同valid，
    // 因此其valid_pe11应当同时有效。
    // 使用AND可以避免任意子块无效时误报有效结果。
    // -------------------------------------------------------------
    always_comb begin
        valid_pe32 =
            valid_sub[0] &
            valid_sub[1] &
            valid_sub[2] &
            valid_sub[3];
    end

endmodule
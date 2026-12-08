// One multi-cycle arithmetic lane. Caller supplies validated parameters.
module xrequant_reg_lane (
    input  logic clk,
    input  logic rst_n,
    input  logic i_flush,
    input  logic i_valid,
    output logic o_ready,
    input  logic [63:0] i_input,
    input  logic signed [63:0] i_multiplier,
    input  logic [2:0] i_mode,
    input  logic [5:0] i_shift,
    input  logic signed [31:0] i_zin,
    input  logic signed [31:0] i_zout,
    output logic o_valid,
    input  logic i_ready,
    output logic [63:0] o_result,
    output logic o_error
);
    typedef enum logic [2:0] {IDLE, PREPARE, MULTIPLY, ROUND1, ROUND2, FINALIZE, HOLD} state_t;
    state_t state;
    logic [63:0] input_reg, result_reg;
    logic signed [63:0] multiplier_reg, operand_reg, rounded_reg;
    logic signed [127:0] product_reg;
    logic [2:0] mode_reg;
    logic [5:0] shift_reg, first_shift;
    logic signed [31:0] zin_reg, zout_reg;
    logic error_reg;
    logic signed [63:0] prepared, first_result, second_result;
    logic signed [127:0] product;
    logic [63:0] final_result;
    logic first_error, final_error;
    assign first_shift = (mode_reg == 3'd4) ? 6'd31 : shift_reg;
    xrequant_reg_prepare u_prepare (.i_input(input_reg), .i_mode(mode_reg), .i_zin(zin_reg), .o_operand(prepared));
    xrequant_reg_multiply u_multiply (.i_operand(operand_reg), .i_multiplier(multiplier_reg),
                                    .i_bypass(mode_reg == 3'd0), .o_product(product));
    xrequant_reg_round_first u_round1 (.i_product(product_reg), .i_shift(first_shift),
                                     .o_result(first_result), .o_error(first_error));
    xrequant_reg_round_second u_round2 (.i_value(rounded_reg), .i_shift(shift_reg), .o_result(second_result));
    xrequant_reg_finalize u_finalize (.i_value(rounded_reg), .i_mode(mode_reg), .i_zout(zout_reg),
                                     .o_result(final_result), .o_error(final_error));
    assign o_ready = rst_n && !i_flush && (state == IDLE);
    assign o_valid = rst_n && !i_flush && (state == HOLD);
    assign o_result = o_valid ? result_reg : 64'b0;
    assign o_error = o_valid && error_reg;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            input_reg <= 64'b0; result_reg <= 64'b0;
            multiplier_reg <= 64'sd0; operand_reg <= 64'sd0; rounded_reg <= 64'sd0;
            product_reg <= 128'sd0; mode_reg <= 3'b0; shift_reg <= 6'b0;
            zin_reg <= 32'sd0; zout_reg <= 32'sd0; error_reg <= 1'b0;
        end else if (i_flush) begin
            state <= IDLE; error_reg <= 1'b0; result_reg <= 64'b0;
        end else begin
            case (state)
                IDLE: if (i_valid && o_ready) begin
                    input_reg <= i_input; multiplier_reg <= i_multiplier;
                    mode_reg <= i_mode; shift_reg <= i_shift;
                    zin_reg <= i_zin; zout_reg <= i_zout;
                    result_reg <= 64'b0; error_reg <= 1'b0; state <= PREPARE;
                end
                PREPARE: begin operand_reg <= prepared; state <= MULTIPLY; end
                MULTIPLY: begin product_reg <= product; state <= ROUND1; end
                ROUND1: begin
                    rounded_reg <= first_result;
                    if (first_error) begin error_reg <= 1'b1; state <= HOLD; end
                    // Only mode 4 needs the second rounding stage. Other
                    // modes can finalize the first result one clock sooner.
                    else state <= (mode_reg == 3'd4) ? ROUND2 : FINALIZE;
                end
                ROUND2: begin
                    if (mode_reg == 3'd4) rounded_reg <= second_result;
                    state <= FINALIZE;
                end
                FINALIZE: begin
                    result_reg <= final_error ? 64'b0 : final_result;
                    error_reg <= final_error; state <= HOLD;
                end
                HOLD: if (i_ready) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule

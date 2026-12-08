// Registered standalone test endpoint for the same combinational datapath used
// directly in Wally E. A response handshake remains the setup-commit boundary.
module xrequant_reg_top (
    input logic clk, rst_n, i_flush,
    input logic i_req_valid,
    output logic o_req_ready,
    input logic [31:0] i_req_insn,
    input logic [63:0] i_req_rs1, i_req_rs2, i_req_pc,
    output logic o_rsp_valid,
    input logic i_rsp_ready,
    output logic [4:0] o_rsp_rd,
    output logic [63:0] o_rsp_data,
    output logic o_rsp_wen, o_rsp_exception,
    output logic [5:0] o_rsp_cause,
    output logic [63:0] o_rsp_tval, o_rsp_pc
);
typedef enum logic [1:0] {
    IDLE,
    EXECUTE,
    RESPONSE
} state_t;

state_t state;

logic [31:0] insn_reg;

logic [63:0] rs1_reg;
logic [63:0] rs2_reg;
logic [63:0] pc_reg;
logic [63:0] result_reg;

logic exception_reg;

logic [4:0] cause_reg;
logic [4:0] rd;

logic cfg_op;
logic zp_op;
logic scalar_op;
logic p2_op;
logic exception;

logic [4:0] cause;
logic [63:0] result;

logic cfg_valid;
logic zp_valid;
logic unused_cfg_data_ok;

logic [2:0] mode;
logic [5:0] shift;

logic signed [31:0] zin;
logic signed [31:0] zout;

logic cfg_commit;
logic zp_commit;

xrequant_reg_cfg u_cfg (
    .clk(clk),
    .rst_n(rst_n),
    .i_cfg_we(cfg_commit),
    .i_cfg_data(rs1_reg),
    .i_zp_we(zp_commit),
    .i_zin_data(rs1_reg),
    .i_zout_data(rs2_reg),
    .o_cfg_data_ok(unused_cfg_data_ok),
    .o_cfg_valid(cfg_valid),
    .o_zp_valid(zp_valid),
    .o_mode(mode),
    .o_shift(shift),
    .o_zin(zin),
    .o_zout(zout)
);

xrequant_reg_comb u_comb (
    .i_insn(insn_reg),
    .i_rs1(rs1_reg),
    .i_rs2(rs2_reg),
    .i_cfg_valid(cfg_valid),
    .i_zp_valid(zp_valid),
    .i_mode(mode),
    .i_shift(shift),
    .i_zin(zin),
    .i_zout(zout),
    .o_cfg(cfg_op),
    .o_set_zp(zp_op),
    .o_scalar(scalar_op),
    .o_p2(p2_op),
    .o_rd(rd),
    .o_result(result),
    .o_exception(exception),
    .o_cause(cause)
);

assign o_req_ready = rst_n && !i_flush && (state == IDLE);
assign o_rsp_valid = rst_n && !i_flush && (state == RESPONSE);

assign o_rsp_rd = o_rsp_valid ? rd : 5'b0;
assign o_rsp_data = (o_rsp_valid && !exception_reg) ? result_reg : 64'b0;

assign o_rsp_exception = o_rsp_valid && exception_reg;
assign o_rsp_cause = o_rsp_exception ? {1'b0,cause_reg} : 6'b0;
assign o_rsp_tval = o_rsp_exception ? {32'b0,insn_reg} : 64'b0;
assign o_rsp_pc = o_rsp_valid ? pc_reg : 64'b0;
assign o_rsp_wen = o_rsp_valid && !exception_reg && (scalar_op || p2_op) && (rd != 5'd0);

assign cfg_commit = o_rsp_valid && i_rsp_ready && !exception_reg && cfg_op;
assign zp_commit = o_rsp_valid && i_rsp_ready && !exception_reg && zp_op;

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        state <= IDLE;

        insn_reg <= 32'b0;
        rs1_reg <= 64'b0;
        rs2_reg <= 64'b0;
        pc_reg <= 64'b0;

        result_reg <= 64'b0;
        exception_reg <= 1'b0;
        cause_reg <= 5'b0;
    end else if (i_flush) begin
        state <= IDLE;

        result_reg <= 64'b0;
        exception_reg <= 1'b0;
        cause_reg <= 5'b0;
    end else case (state)
        IDLE: begin
            if (i_req_valid && o_req_ready) begin
                state <= EXECUTE;

                insn_reg <= i_req_insn;
                pc_reg <= i_req_pc;

                rs1_reg <= (i_req_insn[19:15] == 5'd0) ? 64'b0 : i_req_rs1;
                rs2_reg <= (i_req_insn[24:20] == 5'd0) ? 64'b0 : i_req_rs2;

                result_reg <= 64'b0;
                exception_reg <= 1'b0;
                cause_reg <= 5'b0;
                
            end
        end
        
        EXECUTE: begin
            state <= RESPONSE;
            
            result_reg <= result;
            exception_reg <= exception;
            cause_reg <= cause;
        end
        
        RESPONSE: begin
            if (i_rsp_ready) begin
                state <= IDLE;
            end
        end

        default: state <= IDLE;
    endcase
end

endmodule

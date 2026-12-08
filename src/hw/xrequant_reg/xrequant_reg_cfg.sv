// New register-based configuration; independent of the old buffer engine.
module xrequant_reg_cfg (
    input  logic        clk,
    input  logic        rst_n,

    input  logic        i_cfg_we,
    input  logic [63:0] i_cfg_data,
    input  logic        i_zp_we,
    input  logic [63:0] i_zin_data,
    input  logic [63:0] i_zout_data,
    output logic        o_cfg_data_ok,
    output logic        o_cfg_valid,
    output logic        o_zp_valid,
    output logic [2:0]  o_mode,
    output logic [5:0]  o_shift,
    output logic signed [31:0] o_zin,
    output logic signed [31:0] o_zout
);
logic [2:0] mode_in;
logic [5:0] shift_in;
logic [31:0] unused_zin_upper, unused_zout_upper;

assign unused_zin_upper = i_zin_data[63:32];
assign unused_zout_upper = i_zout_data[63:32];

assign mode_in = i_cfg_data[2:0];
assign shift_in = i_cfg_data[8:3];

assign o_cfg_data_ok = (i_cfg_data[63:9] == 55'b0) && (mode_in <= 3'd4) &&
                        ((mode_in == 3'd4) ? (shift_in <= 6'd31) : (shift_in != 6'd0));
                        
always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        o_cfg_valid <= 1'b0;
        o_zp_valid <= 1'b0;
        o_mode <= 3'b0;
        o_shift <= 6'b0;
        o_zin <= 32'sd0;
        o_zout <= 32'sd0;
    end else begin
        if (i_cfg_we && o_cfg_data_ok) begin
            o_mode <= mode_in;
            o_shift <= shift_in;
            o_cfg_valid <= 1'b1;
        end
        if (i_zp_we) begin
            o_zin <= $signed(i_zin_data[31:0]);
            o_zout <= $signed(i_zout_data[31:0]);
            o_zp_valid <= 1'b1;
        end
    end
end
endmodule

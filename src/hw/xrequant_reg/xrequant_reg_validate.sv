module xrequant_reg_validate (
    input  logic        i_cfg_valid,
    input  logic        i_zp_valid,
    input  logic        i_packed,
    input  logic [2:0]  i_mode,
    input  logic [5:0]  i_shift,
    input  logic signed [63:0] i_multiplier,
    input  logic signed [31:0] i_zin,
    input  logic signed [31:0] i_zout,
    output logic        o_ok
);
wire config_ok;
wire mode_params_ok;
wire packing_ok;
wire zero_points_ok;

assign config_ok = i_cfg_valid && i_zp_valid && (i_mode <= 3'd4);

assign mode_params_ok = (i_mode == 3'd4) ? 
                        ((i_shift <= 6'd31) &&
                        (i_multiplier >= 64'sh0000_0000_0000_0001) &&
                        (i_multiplier <= 64'sh0000_0000_7FFF_FFFF)) : 
                        (i_shift != 6'd0);

assign packing_ok = !i_packed || (i_mode == 3'd2) || (i_mode == 3'd4);

assign zero_points_ok = (i_mode == 3'd3) ? 
                        (i_zout == 32'sh0000_0000) : 
                        ((i_zin == 32'sh0000_0000) && 
                        ((i_mode != 3'd0) || (i_zout == 32'sh0000_0000)));

assign o_ok = config_ok && mode_params_ok && packing_ok && zero_points_ok;

endmodule

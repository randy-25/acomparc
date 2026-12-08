module xtile_cfg_reg(
    input logic clk,
    input logic rst_n,

    input logic cfg_we,
    input logic [63:0] cfg_data_in,

    output logic [63:0] cfg_data_out,
    output logic cfg_written,

    output logic a_type,
    output logic b_type,
    output logic [2:0] tile_rows,
    output logic [2:0] tile_columns,
    output logic [9:0] m_dim,
    output logic [9:0] n_dim,
    output logic [9:0] k_dim
);

reg [63:0] r_cfg_data;
reg r_cfg_written;

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_cfg_data <= '0;
        r_cfg_written <= 1'b0;
    end else begin
        if (cfg_we) begin
            r_cfg_data <= cfg_data_in;
            r_cfg_written <= 1'b1;
        end
    end
end

assign cfg_data_out = r_cfg_data;
assign cfg_written = r_cfg_written;

assign a_type = r_cfg_data[0];
assign b_type = r_cfg_data[1];

assign tile_rows = r_cfg_data[4:2];
assign tile_columns = r_cfg_data[7:5];

assign m_dim = r_cfg_data[17:8];
assign n_dim = r_cfg_data[27:18];
assign k_dim = r_cfg_data[37:28];

endmodule
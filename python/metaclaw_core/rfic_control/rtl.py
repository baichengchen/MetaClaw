"""Generate synthesizable Verilog from the single register specification.

The output is a control-domain RTL design, not placed gates or qualified RF
switch drivers. Native simulation is a separate, explicitly admitted action.
"""
from . import register_spec as spec


def generate_rtl(*, core_only=False):
    constants=[]
    for prefix,table in [('OP',spec.OPCODES),('RESP',spec.STATUS_CODES),('ADDR',spec.ADDRESS)]:
        constants.extend(f"localparam [7:0] {prefix}_{name}=8'h{value:02x};" for name,value in table.items())
    reset=[]; declarations=[]; reads=[]
    dynamic={'STATUS':'status_word'}
    for r in spec.REGISTERS:
        if r['name']=='STATUS':
            reads.append(f"ADDR_STATUS: read_register=status_word;")
        else:
            ident=r['name'].lower()
            declarations.append(f'reg [15:0] {ident};')
            reset.append(f"{ident} <= 16'h{r['reset_value']:04x};")
            reads.append(f"ADDR_{r['name']}: read_register={ident};")
    replacements={'@@CONSTANTS@@':'\n'.join(constants),'@@DECLARATIONS@@':'\n'.join(declarations),
        '@@RESET@@':'\n'.join(reset),'@@READS@@':'\n'.join(reads),
        '@@CRC@@':f"8'h{spec.CRC_POLYNOMIAL:02x}", '@@FRAME_BITS@@':str(spec.FRAME_BITS),
        '@@MUTE@@':str(spec.SEQUENCER_FIXTURE['mute_ticks']),
        '@@BREAK@@':str(spec.SEQUENCER_FIXTURE['break_ticks']),
        '@@SETTLE@@':str(spec.SEQUENCER_FIXTURE['settle_ticks']),
        '@@HIGH@@':str(spec.TIMING_FIXTURE['sclk_high_min_ctrl_periods']),
        '@@LOW@@':str(spec.TIMING_FIXTURE['sclk_low_min_ctrl_periods']),
        '@@SETUP@@':str(spec.TIMING_FIXTURE['cs_setup_min_ctrl_periods']),
        '@@HOLD@@':str(spec.TIMING_FIXTURE['cs_hold_min_ctrl_periods']),
        '@@GAP@@':str(spec.TIMING_FIXTURE['cs_high_gap_min_ctrl_periods']),
        '@@PERIOD@@':str(int(spec.TIMING_FIXTURE['control_clock_hz']/spec.TIMING_FIXTURE['spi_clock_max_hz'])),
        '@@FAULT_MASK@@':f"16'h{spec.FAULT_MASK:04x}",
        '@@EXTERNAL_FAULT@@':f"16'h{1 << spec.FAULT_BITS['EXTERNAL_FAULT']:04x}",
        '@@ABORTED_FAULT@@':f"16'h{1 << spec.FAULT_BITS['COMMIT_ABORTED']:04x}"}
    source=_SOURCE
    for key,value in replacements.items(): source=source.replace(key,value)
    if '@@' in source: raise ValueError('Unexpanded RTL specification token')
    if core_only:
        # A physical pad owns tri-state behavior. Never ask generic logic
        # synthesis to infer the electrical pad from a behavioral Z value.
        source=source.replace('output wire MISO, MISO_OE,','output wire MISO_DATA, MISO_OE,')
        source=source.replace("assign MISO=MISO_OE ? tx_shift[FRAME_BITS-1] : 1'bz;",
                              'assign MISO_DATA=tx_shift[FRAME_BITS-1];')
    return source


_SOURCE=r'''// Generated from rfic_control.register_spec; do not edit generated constants.
// Logic simulation only. No PDK timing, level-shifter, pad or fabrication claim.
module rfic_phase_control #(
 parameter integer MUTE_TICKS=@@MUTE@@,
 parameter integer BREAK_TICKS=@@BREAK@@,
 parameter integer SETTLE_TICKS=@@SETTLE@@
)(input wire CTRL_CLK, RESET_N, CS_N, SCLK, MOSI, HW_MUTE, FAULT_IN,
  output wire MISO, MISO_OE,
  output reg [15:0] phase_sel, phase_sel_n,
  output wire rf_enable, output wire busy);
@@CONSTANTS@@
@@DECLARATIONS@@
localparam integer FRAME_BITS=@@FRAME_BITS@@;
localparam [2:0] IDLE_MUTED=0, APPLYING=1, SETTLING=2, ACTIVE=3, FAULT=4;
reg [2:0] state;
reg [31:0] sequence_ticks;
reg [15:0] pending_phase, pending_control;
reg [1:0] reset_pipe;
// Reset asserts asynchronously and releases after two CTRL_CLK edges.
always @(posedge CTRL_CLK or negedge RESET_N)
 if (!RESET_N) reset_pipe<=0; else reset_pipe<={reset_pipe[0],1'b1};
wire reset_ready=reset_pipe[1];
reg [1:0] cs_pipe,sclk_pipe,mosi_pipe,fault_pipe;
reg cs_previous,sclk_previous;
wire cs_start=cs_previous && !cs_pipe[1];
wire cs_end=!cs_previous && cs_pipe[1];
wire sclk_rise=!sclk_previous && sclk_pipe[1];
wire sclk_fall=sclk_previous && !sclk_pipe[1];
reg [FRAME_BITS-1:0] rx_shift,tx_shift,pending_response;
reg [6:0] bit_count;
reg receiving,frame_timing_error,seen_rise;
reg [31:0] cs_high_ticks,cs_low_ticks,sclk_level_ticks,rise_ticks,last_edge_ticks;
wire dirty=(phase_shadow!=phase_active)||(control_shadow!=control_active);
assign busy=(state==APPLYING)||(state==SETTLING);
assign rf_enable=RESET_N && reset_ready && (state==ACTIVE) && control_active[0] && !HW_MUTE && !FAULT_IN;
assign MISO_OE=RESET_N && reset_ready && !CS_N;
assign MISO=MISO_OE ? tx_shift[FRAME_BITS-1] : 1'bz;
wire [15:0] status_word={12'b0,dirty,(|fault_flags),rf_enable,busy};

function [7:0] crc32;
 input [31:0] bytes;
 reg [7:0] value;
 integer i;
 begin
  value=0;
  for (i=31;i>=0;i=i-1)
   if (value[7]^bytes[i]) value={value[6:0],1'b0}^@@CRC@@;
   else value={value[6:0],1'b0};
  crc32=value;
 end
endfunction
function [39:0] response;
 input [7:0] code,address;
 input [15:0] value;
 reg [31:0] body;
 begin body={code,address,value}; response={body,crc32(body)}; end
endfunction
function [15:0] read_register;
 input [7:0] address;
 begin
  case(address)
@@READS@@
   default: read_register=0;
  endcase
 end
endfunction
function valid_address;
 input [7:0] address;
 begin
  case(address)
   ADDR_DEVICE_ID,ADDR_PROTOCOL_VERSION,ADDR_STATUS,ADDR_PHASE_SHADOW,ADDR_PHASE_ACTIVE,
   ADDR_CONTROL_SHADOW,ADDR_CONTROL_ACTIVE,ADDR_COMMIT_SEQUENCE,ADDR_FAULT_FLAGS: valid_address=1;
   default: valid_address=0;
  endcase
 end
endfunction
wire [7:0] opcode=rx_shift[39:32],address=rx_shift[31:24];
wire [15:0] data=rx_shift[23:8];

always @(posedge CTRL_CLK or negedge RESET_N) begin
 if(!RESET_N) begin
  cs_pipe<=3; sclk_pipe<=0; mosi_pipe<=0; fault_pipe<=0;
  cs_previous<=1; sclk_previous<=0;
 end else if(!reset_ready) begin
  cs_pipe<=3; sclk_pipe<=0; mosi_pipe<=0; fault_pipe<=0;
  cs_previous<=1; sclk_previous<=0;
 end else begin
  cs_pipe<={cs_pipe[0],CS_N}; sclk_pipe<={sclk_pipe[0],SCLK};
  mosi_pipe<={mosi_pipe[0],MOSI}; fault_pipe<={fault_pipe[0],FAULT_IN};
  cs_previous<=cs_pipe[1]; sclk_previous<=sclk_pipe[1];
 end
end
always @(posedge CTRL_CLK or negedge RESET_N) begin
 if(!RESET_N) begin
@@RESET@@
  state<=IDLE_MUTED; sequence_ticks<=0; pending_phase<=0; pending_control<=0;
  phase_sel<=0;phase_sel_n<=16'hffff;
  rx_shift<=0;tx_shift<=0;pending_response<=0;bit_count<=0;
  receiving<=0;frame_timing_error<=0;seen_rise<=0;
  cs_high_ticks<=0;cs_low_ticks<=0;sclk_level_ticks<=0;rise_ticks<=0;last_edge_ticks<=0;
 end else if(reset_ready) begin
  if(cs_pipe[1]) begin
   if(cs_high_ticks!=32'hffffffff) cs_high_ticks<=cs_high_ticks+1;
   cs_low_ticks<=0;
  end else begin
   cs_high_ticks<=0;
   if(cs_low_ticks!=32'hffffffff) cs_low_ticks<=cs_low_ticks+1;
  end
  if(sclk_level_ticks!=32'hffffffff) sclk_level_ticks<=sclk_level_ticks+1;
  if(rise_ticks!=32'hffffffff) rise_ticks<=rise_ticks+1;
  if(last_edge_ticks!=32'hffffffff) last_edge_ticks<=last_edge_ticks+1;
  if(sclk_rise||sclk_fall) begin sclk_level_ticks<=0;last_edge_ticks<=0;end
  if(cs_start) begin
   rx_shift<=0;tx_shift<=pending_response;bit_count<=0;receiving<=1;seen_rise<=0;
   frame_timing_error<=(cs_high_ticks<@@GAP@@)||(sclk_pipe[1]!=0);
  end
  if(receiving && !cs_pipe[1]) begin
   if(sclk_rise) begin
    if(sclk_level_ticks+1<@@LOW@@ || (!seen_rise && cs_low_ticks<@@SETUP@@) ||
       (seen_rise && rise_ticks+1<@@PERIOD@@)) frame_timing_error<=1;
    seen_rise<=1;rise_ticks<=0;
    rx_shift<={rx_shift[FRAME_BITS-2:0],mosi_pipe[1]};
    if(bit_count<FRAME_BITS+1) bit_count<=bit_count+1;
   end
   if(sclk_fall) begin
    if(sclk_level_ticks+1<@@HIGH@@) frame_timing_error<=1;
    tx_shift<={tx_shift[FRAME_BITS-2:0],1'b0};
   end
  end
  if(cs_end && receiving) begin
   receiving<=0;
   if(bit_count!=FRAME_BITS) pending_response<=response(RESP_BAD_LENGTH,0,0);
   else if(frame_timing_error || last_edge_ticks<@@HOLD@@ || sclk_pipe[1])
     pending_response<=response(RESP_SEQUENCE_FAILURE,0,0);
   else if(crc32(rx_shift[39:8])!=rx_shift[7:0]) pending_response<=response(RESP_BAD_CRC,0,0);
   else if(opcode>OP_CLEAR_FAULTS) pending_response<=response(RESP_BAD_OPCODE,address,0);
   else if(busy && opcode!=OP_NOP && opcode!=OP_READ) pending_response<=response(RESP_BUSY,address,0);
   else case(opcode)
    OP_NOP: begin
     if(address!=0) pending_response<=response(RESP_BAD_ADDRESS,address,0);
     else if(data!=0) pending_response<=response(RESP_RESERVED_BITS,address,0);
     else pending_response<=response(RESP_OK,0,0);
    end
    OP_READ: begin
     if(data!=0) pending_response<=response(RESP_RESERVED_BITS,address,0);
     else if(!valid_address(address)) pending_response<=response(RESP_BAD_ADDRESS,address,0);
     else pending_response<=response(RESP_OK,address,read_register(address));
    end
    OP_WRITE: begin
     if(address!=ADDR_PHASE_SHADOW && address!=ADDR_CONTROL_SHADOW)
      pending_response<=response(RESP_BAD_ADDRESS,address,0);
     else if(address==ADDR_CONTROL_SHADOW && (data & 16'hfffe)!=0)
      pending_response<=response(RESP_RESERVED_BITS,address,0);
     else begin
      if(address==ADDR_PHASE_SHADOW) phase_shadow<=data;else control_shadow<=data;
      pending_response<=response(RESP_OK,address,data);
     end
    end
    OP_COMMIT: begin
     if(address!=0) pending_response<=response(RESP_BAD_ADDRESS,address,0);
     else if(data!=0) pending_response<=response(RESP_RESERVED_BITS,address,0);
     else if(fault_pipe[1] || (|fault_flags)) pending_response<=response(RESP_SEQUENCE_FAILURE,0,commit_sequence);
     else begin
      pending_phase<=phase_shadow;pending_control<=control_shadow;
      sequence_ticks<=0;state<=APPLYING;
      pending_response<=response(RESP_OK,0,commit_sequence);
     end
    end
    OP_CLEAR_FAULTS: begin
     if(address!=0) pending_response<=response(RESP_BAD_ADDRESS,address,0);
     else if((data & ~@@FAULT_MASK@@)!=0) pending_response<=response(RESP_RESERVED_BITS,address,0);
     else begin
      fault_flags<=(fault_flags & ~data) | (fault_pipe[1] ? @@EXTERNAL_FAULT@@ : 16'b0);
      pending_response<=response(RESP_OK,0,(fault_flags & ~data) | (fault_pipe[1] ? @@EXTERNAL_FAULT@@ : 16'b0));
      if(((fault_flags & ~data)==0) && !fault_pipe[1] && state==FAULT) state<=IDLE_MUTED;
     end
    end
   endcase
  end
  if(busy) begin
   sequence_ticks<=sequence_ticks+1;
   if(sequence_ticks+1==MUTE_TICKS) begin phase_sel<=0;phase_sel_n<=0;end
   if(sequence_ticks+1==MUTE_TICKS+BREAK_TICKS) begin
    phase_sel<=pending_phase;phase_sel_n<=~pending_phase;state<=SETTLING;
   end
   if(sequence_ticks+1>=MUTE_TICKS+BREAK_TICKS+SETTLE_TICKS) begin
    phase_active<=pending_phase;control_active<=pending_control;commit_sequence<=commit_sequence+1;
    state<=pending_control[0] ? ACTIVE : IDLE_MUTED;
   end
  end
  // Physical faults take priority over protocol acceptance and sequence progress.
  if(fault_pipe[1]) begin
   fault_flags<=fault_flags|@@EXTERNAL_FAULT@@|(busy ? @@ABORTED_FAULT@@ : 16'b0);
   phase_sel<=0;phase_sel_n<=0;state<=FAULT;
  end
 end
end
endmodule
'''

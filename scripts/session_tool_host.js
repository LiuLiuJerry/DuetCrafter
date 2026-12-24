// @exec: {"yield_time_ms": 60000, "max_output_tokens": 20000}
// Use the same pragma on every functions.exec that evaluates these helpers.
// An eval() cannot change its enclosing exec's platform wait window.
// Load this source once in functions.exec; its helpers use the same tools object.
// Every call waits locally for a complete packet and automatically emits images.
// A platform-level exec yield may require functions.wait; do not poll the PTY separately.
const quote = s => "'" + s.replace(/'/g, "'\\''") + "'";
const hostWaitMs = 30000;
async function completePacket(result, session) {
  let buffer = result.output || "";
  while (true) {
    const lines = buffer.split("\n");
    for (const line of lines) {
      if (!line.trim().startsWith('{')) continue;
      let packet; try { packet = JSON.parse(line); } catch { continue; }
      if (packet.published) {
        store('assembly_host_session', null);
        text(JSON.stringify(packet.published));
        return;
      }
      if (!packet.blocks) continue;
      store('assembly_host_session', session);
      store('assembly_host_packet_file', packet.packet_file);
      for (const block of packet.blocks) {
        if (block.type === 'image') {
          image((await tools.view_image({path:block.path, detail:'original'})).image_url,'original');
        } else {
          let body = '';
          for (const path of block.chunks) {
            const part = await tools.exec_command({cmd:'cat -- '+quote(path), max_output_tokens:10000});
            if (part.exit_code !== 0 || part.original_token_count > 10000) throw Error('Incomplete host text block');
            body += part.output;
          }
          text(body);
        }
      }
      return;
    }
    if (!result.session_id && result.exit_code !== undefined) throw Error('Resident assembly host exited before a complete packet: '+buffer.slice(-2000));
    // Tool wait, never another model turn merely to check process output.
    result = await tools.write_stdin({session_id:session, chars:'', yield_time_ms:hostWaitMs, max_output_tokens:10000});
    buffer += result.output || '';
  }
}
async function startAssemblyHost(cmd) {
  const result = await tools.exec_command({cmd, tty:true, yield_time_ms:hostWaitMs, max_output_tokens:10000});
  if (!result.session_id) throw Error('Assembly host did not remain resident');
  store('assembly_host_session',result.session_id);
  await completePacket(result,result.session_id);
}
async function assemblyHost(command) {
  const session=load('assembly_host_session');
  if (!session) throw Error('Start the resident assembly host first');
  const result=await tools.write_stdin({session_id:session,chars:JSON.stringify(command)+'\n',yield_time_ms:hostWaitMs,max_output_tokens:10000});
  await completePacket(result,session);
}

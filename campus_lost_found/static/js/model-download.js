// Keep large ONNX transfers short enough to retry independently.
export function createModelFetch(fetchImpl, {
  origin,
  chunkBytes = 4 * 1024 * 1024,
  maxBytes = 250 * 1024 * 1024,
  attempts = 3,
  timeoutMs = 45000,
  retryDelayMs = 400,
  onProgress = () => {},
} = {}) {
  if (!origin) throw new Error('缺少模型代理站点地址。');
  return async function modelFetch(input, init = {}) {
    const isRequest = typeof Request !== 'undefined' && input instanceof Request;
    const url = new URL(isRequest ? input.url : String(input), origin);
    const method = String(init.method || (isRequest ? input.method : 'GET')).toUpperCase();
    const baseHeaders = new Headers(init.headers || (isRequest ? input.headers : undefined));
    if (method !== 'GET' || url.origin !== origin ||
        !url.pathname.startsWith('/model-proxy/') || !url.pathname.endsWith('.onnx') ||
        baseHeaders.has('Range')) {
      return fetchImpl(input, init);
    }

    const callerSignal = init.signal || (isRequest ? input.signal : undefined);
    let expectedTotal = null;
    let expectedEtag = null;
    let responseHeaders = null;

    async function readChunk(start, wantedEnd) {
      let lastError;
      for (let attempt = 0; attempt < attempts; attempt++) {
        if (callerSignal?.aborted) throw callerSignal.reason || new Error('下载已取消。');
        const controller = new AbortController();
        const forwardAbort = () => controller.abort(callerSignal.reason);
        callerSignal?.addEventListener('abort', forwardAbort, {once: true});
        const timer = setTimeout(() => controller.abort(new Error('模型分段下载超时。')), timeoutMs);
        let response;
        try {
          const headers = new Headers(baseHeaders);
          headers.set('Range', `bytes=${start}-${wantedEnd}`);
          if (expectedEtag && !expectedEtag.startsWith('W/')) headers.set('If-Range', expectedEtag);
          response = await fetchImpl(input, {
            ...init, method: 'GET', headers, cache: 'no-store', signal: controller.signal,
          });
          if (response.status !== 206) {
            throw new Error(`模型分段请求返回 HTTP ${response.status}，需要服务器支持 Range。`);
          }
          const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(response.headers.get('Content-Range') || '');
          if (!match) throw new Error('模型响应缺少有效的 Content-Range。');
          const [, first, last, total] = match.map(Number);
          if (!Number.isSafeInteger(total) || total <= 0 || total > maxBytes ||
              first !== start || last !== Math.min(wantedEnd, total - 1)) {
            throw new Error('模型分段范围或文件大小不正确。');
          }
          const etag = response.headers.get('ETag');
          if (expectedTotal !== null && (total !== expectedTotal || etag !== expectedEtag)) {
            throw new Error('下载过程中模型文件发生变化，请刷新后重试。');
          }
          const data = new Uint8Array(await response.arrayBuffer());
          if (data.byteLength !== last - first + 1) throw new Error('模型分段传输不完整。');
          return {data, total, etag, headers: response.headers};
        } catch (error) {
          lastError = error;
          try {await response?.body?.cancel();} catch {}
          if (callerSignal?.aborted) throw callerSignal.reason || error;
          if (attempt + 1 < attempts && retryDelayMs > 0) {
            await new Promise(resolve => setTimeout(resolve, retryDelayMs * (attempt + 1)));
          }
        } finally {
          clearTimeout(timer);
          callerSignal?.removeEventListener('abort', forwardAbort);
        }
      }
      throw new Error(`模型下载失败（字节 ${start}-${wantedEnd}，已尝试 ${attempts} 次）：${lastError?.message || lastError}`);
    }

    const first = await readChunk(0, chunkBytes - 1);
    expectedTotal = first.total;
    expectedEtag = first.etag;
    responseHeaders = new Headers(first.headers);
    const bytes = new Uint8Array(expectedTotal);
    bytes.set(first.data, 0);
    let completed = first.data.length;
    onProgress({url: url.href, loaded: completed, total: expectedTotal});
    while (completed < expectedTotal) {
      const chunk = await readChunk(completed, Math.min(completed + chunkBytes - 1, expectedTotal - 1));
      bytes.set(chunk.data, completed);
      completed += chunk.data.length;
      onProgress({url: url.href, loaded: completed, total: expectedTotal});
    }
    // Return a complete ordinary 200 response to Transformers.js and its model cache.
    responseHeaders.delete('Content-Range');
    responseHeaders.delete('Content-Encoding');
    responseHeaders.delete('Transfer-Encoding');
    responseHeaders.set('Content-Length', String(expectedTotal));
    return new Response(bytes, {status: 200, statusText: 'OK', headers: responseHeaders});
  };
}

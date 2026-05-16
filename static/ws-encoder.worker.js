// ws-encoder.worker.js
let enc = null;
let useWebP = false;

self.onmessage = async (e) => {
  const { type } = e.data || {};
  if (type === "init") {
    useWebP = e.data.useWebP;
    return;
  }
  if (type === "frame") {
    const { bitmap, quality = 0.75 } = e.data;

    // WebCodecsがあれば最速
    if ("ImageEncoder" in self && useWebP) {
      try {
        const chunks = [];
        const encoder = new ImageEncoder({ type: "image/webp", quality });
        const { readable } = await encoder.encode(bitmap);
        const reader = readable.getReader();
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          chunks.push(value);
        }
        const blob = new Blob(chunks, { type: "image/webp" });
        const ab = await blob.arrayBuffer();
        bitmap.close();
        postMessage({ ok: true, ab }, [ab]);
        return;
      } catch (e) { /* fallbackへ */ }
    }

    // Fallback: OffscreenCanvas.convertToBlob → JPEG
    try {
      const oc = new OffscreenCanvas(bitmap.width, bitmap.height);
      const ctx = oc.getContext("2d");
      ctx.drawImage(bitmap, 0, 0);
      const blob = await oc.convertToBlob({ type: "image/jpeg", quality });
      const ab = await blob.arrayBuffer();
      bitmap.close();
      postMessage({ ok: true, ab }, [ab]);
    } catch (e) {
      bitmap.close();
      postMessage({ ok: false, error: String(e) });
    }
  }
};

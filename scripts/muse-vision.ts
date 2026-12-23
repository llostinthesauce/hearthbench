// Pi compatibility for Muse 1.5 on oMLX builds missing use_ij_pos_encoding.
// Keep original attachments in Pi. Only the local outbound payload is padded.
import { spawnSync } from "node:child_process";
import { realpathSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
  pi.on("before_provider_request", (event, ctx) => {
    if (ctx.model?.provider !== "omlx" || ctx.model.id !== "muse15") return;
    const body = event.payload as any;
    if (!Array.isArray(body?.messages)) return;
    for (const message of body.messages) {
      if (!Array.isArray(message.content)) continue;
      for (const part of message.content) {
        if (part.type !== "image_url") continue;
        const url = part.image_url?.url;
        const prefix = typeof url === "string" && /^data:image\/(png|jpeg|webp|gif);base64,/i.exec(url);
        if (prefix && url.length < 24 * 1024 * 1024) {
          const dir = dirname(realpathSync(fileURLToPath(import.meta.url)));
          const result = spawnSync(resolve(dir, "../.venv/bin/python"),
            ["-I", resolve(dir, "muse_square.py")], {
              input: Buffer.from(url.slice(prefix[0].length), "base64"),
              timeout: 10000, maxBuffer: 16 * 1024 * 1024,
            });
          if (result.status === 0 && result.stdout.length) {
            part.image_url.url = "data:image/png;base64," + result.stdout.toString("base64");
            continue;
          }
        }
        delete part.image_url;
        Object.assign(part, {type: "text", text: "[Image omitted. Muse needs a local PNG, JPEG, WebP or GIF under 18 MiB and 32 megapixels.]"});
        ctx.ui.notify("Muse could not prepare an image. Attachment omitted.", "warning");
      }
    }
    return body;
  });
}

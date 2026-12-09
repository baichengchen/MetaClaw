import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import pngToIco from "png-to-ico";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const pngPath = path.join(root, "imgs", "Logo_NoText.png");
const icoPath = path.join(root, "imgs", "Logo_NoText.ico");

if (!fs.existsSync(pngPath)) {
  throw new Error(`Brand PNG not found: ${pngPath}`);
}

const iconBuffer = await pngToIco(pngPath);
fs.writeFileSync(icoPath, iconBuffer);
console.log(`Wrote brand icon to ${icoPath}`);

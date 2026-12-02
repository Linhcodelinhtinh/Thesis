import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
const mod=pathToFileURL(path.join(process.argv[2],"@oai/artifact-tool/dist/artifact_tool.mjs")).href;
const {FileBlob,PresentationFile}= await import(mod);
for(const [label,name] of [["before","bao-ve-khoa-luan-ban-co-minh-chung"],["after","bao-ve-khoa-luan-anh-dung-chieu"]]){
  const deck=await PresentationFile.importPptx(await FileBlob.load(path.resolve("output",name+".pptx")));
  if(deck.slides.items.length!==30) throw Error("Expected 30 slides");
  for(const n of [2,3,9,13,25]) {
    const image=await deck.export({slide:deck.slides.items[n-1],format:"png",scale:0.72});
    await fs.writeFile(path.resolve("tmp/canva-defense-assets",`qa-${label}-${n}.png`),new Uint8Array(await image.arrayBuffer()));
  }
}

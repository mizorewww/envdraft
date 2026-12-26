// In-memory only. No local file reads, code execution, or TypeScript plugins.
const ts=require('typescript'), fs=require('node:fs');
function rename({files,anchor,position,newName}) {
  const names=Object.keys(files);
  if (!names.includes(anchor) || !/^[A-Za-z_$][\w$]*$/.test(newName)) throw new Error("bad anchor");
  const host={
    getCompilationSettings:()=>({noLib:true,types:[],target:ts.ScriptTarget.ESNext,
      moduleResolution:ts.ModuleResolutionKind.Node10,jsx:ts.JsxEmit.Preserve}),
    getScriptFileNames:()=>names, getScriptVersion:()=>'1',
    getScriptSnapshot:n=>Object.hasOwn(files,n)?ts.ScriptSnapshot.fromString(files[n]):undefined,
    getCurrentDirectory:()=>'/', getDefaultLibFileName:()=>'/lib.d.ts',
    fileExists:n=>Object.hasOwn(files,n), readFile:n=>Object.hasOwn(files,n)?files[n]:undefined,
    directoryExists:n=>names.some(x=>x.startsWith(n+'/') || n==='/')
  };
  const service=ts.createLanguageService(host);
  try {
    const locations=service.findRenameLocations(anchor,position,false,false,
      {providePrefixAndSuffixTextForRename:true}) || [];
    const result={...files};
    for(const {fileName:n,textSpan:t,prefixText,suffixText} of locations.sort((a,b)=>b.textSpan.start-a.textSpan.start)){
      const s=result[n];
      result[n]=s.slice(0,t.start)+(prefixText||'')+newName+(suffixText||'')+s.slice(t.start+t.length);
    }
    return {files: result, locations: locations.length};
  } finally {
    service.dispose();
  }
}
if (process.argv.includes('--worker')) {
  // Only TypeScript itself stays resident. Each request gets a fresh program.
  const lines = require('node:readline').createInterface({input: process.stdin});
  lines.on('line', line => {
    try { console.log(JSON.stringify(rename(JSON.parse(line)))); }
    catch { console.log('null'); }
  });
} else {
  console.log(JSON.stringify(rename(JSON.parse(fs.readFileSync(0,'utf8')))));
}

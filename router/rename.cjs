// In-memory only. No local file reads, code execution, or TypeScript plugins.
const ts=require('typescript'), fs=require('node:fs');
const {files,anchor,position,newName}=JSON.parse(fs.readFileSync(0,'utf8'));
const names=Object.keys(files);
if (!names.includes(anchor) || !/^[A-Za-z_$][\w$]*$/.test(newName)) process.exit(2);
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
const locations=service.findRenameLocations(anchor,position,false,false,
  {providePrefixAndSuffixTextForRename:true}) || [];
const result={...files};
for(const {fileName:n,textSpan:t,prefixText,suffixText} of locations.sort((a,b)=>b.textSpan.start-a.textSpan.start)){
  const s=result[n];
  result[n]=s.slice(0,t.start)+(prefixText||'')+newName+(suffixText||'')+s.slice(t.start+t.length);
}
service.dispose();
console.log(JSON.stringify({files:result,locations:locations.length}));

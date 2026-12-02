const {finalizePresentation}=await import('file:///C:/Users/Admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools/artifact_tool_utils.mjs');
const workspaceDir=process.cwd();
const validator='C:/Users/Admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools/';
const r=await finalizePresentation({workspaceDir,candidatePath:workspaceDir+'/tmp/canva-defense-assets/candidate.pptx',finalPath:workspaceDir+'/output/bao-ve-khoa-luan-ban-co-minh-chung.pptx',pythonExecutable:process.argv[2],explicitTotalSlideCount:30,requiredNativeTableOwnerSlides:[10,11,12,15,22],fontPolicy:{basis:'design',families:['Arial']},integrityValidatorPath:validator+'inspect_presentation_package_integrity.py',layoutValidatorPath:validator+'inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...[10,11,12,15,22].flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:workspaceDir+'/tmp/canva-defense-assets/validation.json'});
console.log(r);


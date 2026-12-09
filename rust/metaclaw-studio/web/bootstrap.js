// Loading only. State, validation, DOM rendering and runtime requests live in Rust.
// Presentation-only dependency: the original site's KaTeX renders equations.
// It has no solver, workspace, request or application-state ownership.
try {
  // Keep the module, WASM and presentation assets relative to the same release
  // directory. Import inside this boundary so load/export errors are visible.
  const { default: init, mount, mount_shell } = await import('./pkg/metaclaw_studio.js');
  await init();
  document.body.classList.add('metahz-desktop-suite');
  if (document.querySelector('[data-suite-shell-only]')) {
    mount_shell('metahz-shared-header', 'metahz-shared-footer', location.pathname);
  } else {
  mount('studio-root');
  let math;
  const renderEquations=async()=>{
    for(const element of document.querySelectorAll('[data-closed-form-latex]:not([data-typeset])')){
      element.dataset.typeset='true';
      const expression=element.getAttribute('data-closed-form-latex');
      try{
        if(!math){const style=document.createElement('link');style.rel='stylesheet';style.href=new URL('./vendor/katex/katex.min.css',import.meta.url).href;document.head.appendChild(style);math=import('./vendor/katex/katex.mjs');}
        const katex=await math;katex.default.render(expression,element,{throwOnError:true,strict:'error',trust:false,displayMode:true});
      }
      catch{element.textContent=expression;element.title='Equation source; this notation could not be typeset.';}
    }
  };
  const observer=new MutationObserver(renderEquations);observer.observe(document.getElementById('studio-root'),{childList:true,subtree:true});renderEquations();
  }
} catch (error) {
  const host = document.getElementById('studio-root') || document.getElementById('metahz-shared-header');
  const notice = document.createElement('p');
  notice.setAttribute('role', 'alert');
  notice.setAttribute('data-suite-startup-error', 'true');
  notice.textContent = `MetaHz Studio could not start: ${String(error)}`;
  if (host) {
    host.replaceChildren(notice);
  } else {
    // Preserve retained document content when its shell mount point is absent.
    const fallback = document.querySelector('[data-suite-shell-only]') || document.body;
    if (fallback) fallback.prepend(notice);
  }
}

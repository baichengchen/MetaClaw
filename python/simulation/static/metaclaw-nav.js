(function metaclawNavigationBootstrap() {
  "use strict";
  const root = document.getElementById("mcnav-root");
  if (!root || root.dataset.mcnavReady === "true") return;
  const path = window.location.pathname.replace(/\/+$/, "") || "/";
  const file = path.split("/").pop();
  const fileMode = window.location.protocol === "file:";
  const hosted = !fileMode && ["/dashboard", "/dashboard/index.html"].includes(path);
  const publicPath = value => hosted ? value : "https://metahz.ai" + value;
  const resources = [
    {path: "/gallery", label: "Skills", file: "gallery.html"},
    {path: "/learning-studio/papers", label: "Papers", file: "challenges.html", aliases: ["/papers", "/challenges", "/papers-search", "papers_search.html"]},
    {path: "/calc", label: "RF Calculator", file: "calc.html"},
    {path: "/smith", label: "Smith Chart", file: "smith_chart.html"},
    {path: "/terminology", label: "Terminology", file: "terminology.html"},
  ];
  const matches = page => page.path === path || page.file === file || page.aliases?.includes(path) || page.aliases?.includes(file);
  const resource = resources.find(matches);
  const section = resource ? "learning" : ["/3d", "/scene", "/metasurface", "3d.html", "scene.html", "metasurface.html"].includes(path) || ["3d.html", "scene.html", "metasurface.html"].includes(file) ? "metasurface" : path === "/filter" || file === "filter.html" ? "filter" : "dashboard";
  const pages = [
    {id: "home", label: "Home", href: publicPath("/")},
    {id: "dashboard", label: "Dashboard", href: fileMode ? "configurator.html" : hosted ? "/dashboard/" : "/configurator"},
    {id: "metasurface", label: "Metasurface", href: fileMode ? "metasurface.html" : "/metasurface"},
    {id: "antenna", label: "EM", href: publicPath("/em")},
    {id: "filter", label: "Filter", href: publicPath("/filter")},
    {id: "rfic", label: "RFIC", href: publicPath("/rfic")},
    {id: "learning", label: "Learning", href: publicPath("/learning")},
    {id: "mcworld", label: "MCWorld", href: "https://mcworld.metahz.ai/"},
    {id: "roadmap", label: "Roadmap", href: publicPath("/roadmap")},
  ];
  const link = (label, href, active) => {
    const item = document.createElement("a");
    item.textContent = label; item.href = href;
    if (active) item.setAttribute("aria-current", "page");
    return item;
  };
  const nav = document.createElement("nav");
  nav.className = "mcnav"; nav.setAttribute("aria-label", "MetaHz navigation");
  const brand = link("MetaHz.ai", publicPath("/")); brand.className = "mcnav-brand";
  const links = document.createElement("div"); links.className = "mcnav-links";
  pages.forEach(page => links.append(link(page.label, page.href, page.id === section)));
  nav.append(brand, links); root.replaceChildren(nav);
  if (resource) {
    const subnav = document.createElement("nav");
    subnav.className = "mcnav-resources"; subnav.setAttribute("aria-label", "Learning Studio resources");
    resources.forEach(page => subnav.append(link(page.label, fileMode ? page.file : page.path, page === resource)));
    root.append(subnav);
  }
  root.dataset.mcnavReady = "true";
})();

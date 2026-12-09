import { renderThumbnailViews } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/index';

Object.assign(window, {
  async renderItem(kind: string, fileName: string, url: string, onlyView?: string) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not read the design (HTTP ${response.status}).`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    const views = await renderThumbnailViews({ kind, fileName, bytes, studioOnly: onlyView === 'studio' });
    const selected = onlyView ? views.filter(view => view.id === onlyView) : views;
    return Promise.all(selected.map(async ({ blob, ...view }) => {
      const data = new Uint8Array(await blob.arrayBuffer());
      let binary = '';
      for (let i = 0; i < data.length; i += 0x8000) {
        binary += String.fromCharCode(...data.subarray(i, i + 0x8000));
      }
      return { ...view, data: btoa(binary) };
    }));
  },
});

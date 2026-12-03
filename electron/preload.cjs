'use strict';

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('desktopAPI', {
  isDesktop: true,
  listCaptureSources: () => ipcRenderer.invoke('chess:list-sources'),
  selectCaptureSource: (sourceId) => ipcRenderer.invoke('chess:select-source', sourceId),
  setAlwaysOnTop: (flag) => ipcRenderer.invoke('chess:set-always-on-top', !!flag),
  getAlwaysOnTop: () => ipcRenderer.invoke('chess:get-always-on-top'),
});

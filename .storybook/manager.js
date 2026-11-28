import { addons } from 'storybook/manager-api';
import { create } from 'storybook/theming';

// Match OURSPACE 窩室夜祭配色 on the Storybook outer chrome; hide empty addon panel.
addons.setConfig({
  showPanel: false,
  theme: create({
    base: 'dark',
    brandTitle: '窩室 · BXJUDGE 工作台',
    colorPrimary: '#c23a2e',
    colorSecondary: '#d9a441',
    appBg: '#0f1a2e',
    appContentBg: '#14213a',
    appPreviewBg: '#14213a',
    appBorderColor: 'rgba(241, 230, 210, 0.15)',
    appBorderRadius: 12,
    fontBase: '"Noto Sans TC", "Microsoft JhengHei", "PingFang TC", system-ui, sans-serif',
    fontCode: 'ui-monospace, "Cascadia Mono", Consolas, monospace',
    textColor: '#f1e6d2',
    textInverseColor: '#14213a',
    textMutedColor: '#c9bfa8',
    barTextColor: '#c9bfa8',
    barHoverColor: '#e9b95a',
    barSelectedColor: '#e9b95a',
    barBg: '#14213a',
    inputBg: '#1d2f4f',
    inputBorder: 'rgba(241, 230, 210, 0.35)',
    inputTextColor: '#f1e6d2',
    inputBorderRadius: 10,
  }),
});

# 多语言资源 / Internationalization

统一语言包目录。三种语言通过 `web/i18n.js` 运行时切换，选择结果保存在
`localStorage["kpy.lang"]`。

| 语言 | 代码 | 文件 | 说明 |
| --- | --- | --- | --- |
| 简体中文（默认） | `zh-CN` | `zh-CN.json`（空，源语言） | msgid 本身即简体中文，恒等映射，无需查表 |
| 繁體中文 | `zh-TW` | `zh-TW.json` | 以简体中文 msgid 为键 |
| English | `en` | `en.json` | 以简体中文 msgid 为键 |

## 运行时 `window.I18N`

```js
I18N.t("识别完成：{n} 条样本", { n: 10 }); // 取当前语言，支持 {name} 占位符
I18N.setLang("en");                         // 切换、持久化并重渲染 DOM
I18N.onChange((lang) => { /* 重渲染 JS 动态文案 */ });
I18N.apply(document);                       // 应用 data-i18n* 标记
I18N.lang;                                  // 当前语言代码
I18N.SUPPORTED;                             // ["zh-CN", "zh-TW", "en"]
```

## HTML 标记

```html
<h2 data-i18n="赛后数据分析">赛后数据分析</h2>
<p data-i18n-html="含 <b>标记</b> 的文案"></p>
<input data-i18n-placeholder="搜索行号…" placeholder="搜索行号…" />
<span data-i18n-title="..." title="..."></span>
<label data-i18n-aria-label="..."></label>
<select data-lang-select></select> <!-- 运行时自动填充选项并绑定切换 -->
```

## 新增文案

1. 在 HTML 中把简体中文放进 `data-i18n`（含内联标签用 `data-i18n-html`），
   或在 JS 中用 `I18N.t("简体中文 {param}", { param })`。
2. 在 `zh-TW.json` 与 `en.json` 各补一条同名键（占位符名保持一致）。
3. 缺键时自动回退到简体原文，不会报错。

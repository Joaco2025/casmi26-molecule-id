# Skills y agentes de terceros (instalados 2026-11-20)

Revisados antes de instalarlos: estructura, hooks, scripts ejecutables, dominios de red (solo kaggle.com, api.github.com, raw.githubusercontent.com) y patrones peligrosos (`curl | sh`, `rm -rf`, desactivar TLS, lectura de secretos). Ninguno de los repos declara licencia en GitHub salvo donde se indica.

| fuente | commit | licencia | instalado en | notas |
|---|---|---|---|---|
| [wenmin-wu/ds-skills](https://github.com/wenmin-wu/ds-skills) | 718b097 | sin declarar | `.claude/skills/` — 123 skills del dominio `tabular` | copiadas del repo; el CLI de PyPI (`ds-skills-cli`) no se usó porque descarga de la red |
| [OlixIgnacious/agent-skills](https://github.com/OlixIgnacious/agent-skills) | 22fbe42 | sin declarar | `.claude/skills/kaggle-*` (12) y `.claude/agents/kaggle-*.md` (3) | solo el dominio Kaggle; su `install.sh` (pensado para `curl | bash`) no se ejecutó |
| [shepsci/kaggle-skill](https://github.com/shepsci/kaggle-skill) | a47bff9 | MIT (plugin.json) | `.claude/skills/kaggle/` y repo completo en `vendor/kaggle-skill/` | sin hooks; lee credenciales de Kaggle del entorno, `~/.kaggle` o login OAuth, sin enviarlas a otro sitio |
| [TranBaDat2607/claude-code-kaggle-grandmaster](https://github.com/TranBaDat2607/claude-code-kaggle-grandmaster) | 7f21230 | MIT (plugin) | **no instalado**; repo completo en `vendor/claude-code-kaggle-grandmaster/` | ver abajo |
| [TaeyanG4/kaggle-top-solutions-and-strategies](https://github.com/TaeyanG4/kaggle-top-solutions-and-strategies) | 5eed0d0 | CC BY-NC-SA 4.0 | `vendor/kaggle-top-solutions-and-strategies/` + skill propia `.claude/skills/kaggle-top-solutions/` | datos (CSV), no código |

`vendor/` no se commitea (73 MB de terceros); viaja en el zip de yuca.

## Grandmaster: por qué no se instaló automáticamente

19 de sus 41 skills dependen de `${CLAUDE_PLUGIN_ROOT}` (scripts de `kgkit/`, plantillas), así que solo funcionan instalado como plugin. Como plugin trae hooks en `SessionStart`, `UserPromptSubmit`, `PreToolUse` y `PostToolUse`, y entre otras cosas **añade un monitor de hardware a los kernels que empujas a Kaggle**. Eso altera nuestro kernel de inferencia y se cruza con el guardarraíl de yuca.

Si aun así lo quieres, instálalo tú desde el marketplace local, que funciona sin red:

```
/plugin marketplace add ./vendor/claude-code-kaggle-grandmaster
/plugin install kaggle-grandmaster@claude-code-kaggle-grandmaster
```

Desactívalo con `/plugin` antes de empujar el kernel de inferencia.

shepsci también se puede instalar como plugin, en lugar de la skill copiada:

```
/plugin marketplace add ./vendor/kaggle-skill
/plugin install kaggle@shepsci
```

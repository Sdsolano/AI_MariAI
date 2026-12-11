# Primitives compartidas (src/views/teacherAgent/layout/)

Tokens: `teacherAgent.tokens.css` (variables `--ta-*` sobre `.tp-shell`: azules, grises, estados, radios, sombra, espaciado, `--ta-target: 40px`).
Todas se importan con `import X from "../../layout/X"` (importan su propio CSS). Los iconos son componentes de `@tabler/icons-react`.
P2-P6: no modifiquen estas primitives sin avisar; añadan props compatibles.

| Componente | Props |
|---|---|
| `ScreenHeader` | `title` (string; se muestra en MAYÚSCULAS por CSS), `illustration` (node, decorativo), `icon` (icono, alternativa a illustration), `actions` (node a la derecha), `as` (`h1` por defecto), `className` |
| `ContextBar` | `title`, `icon` (def. ajustes), `updatedAt` (string ya formateado, ver `clockLabel()` en `state/constants.js`), `selectors: [{ id, label, value, onChange(event), options: [{value,label}], placeholder, disabled }]`, `children`, `className`. Cada selector lleva `<label htmlFor>` real (useId). `placeholder` (incluso `""`) añade opción vacía |
| `StatCard` | `icon`, `value`, `label`, `tone` (`neutral` \| `warning`), `hint` |
| `StatusPill` | `tone` (`success` \| `warning` \| `info` \| `danger` \| `neutral`), `icon`, `children` (texto OBLIGATORIO: el color nunca es la única señal) |
| `SectionCard` | `title` (si falta, sin cabecera azul), `icon`, `actions`, `children`, `as`, `className`, `flush` (sin padding del cuerpo, para tablas) |
| `ActionButton` | `variant` (`primary` \| `outline`), `icon`, `iconRight`, `block`, `type` (def. `button`), resto de props nativas de `<button>`; `ref` soportado. Altura mínima 40 px, foco visible 3px, `disabled` con opacidad |

Clases CSS: prefijo `ta-` (`ta-btn`, `ta-pill`, `ta-stat-card`, `ta-section-card`, `ta-context-bar`, `ta-screen-header`). Las clases `tp-*` son del CSS heredado de las pantallas.

Estado: las primitives están creadas y verificadas visualmente (1440 px) pero NO se usan aún en pantallas (el DOM de P0 es idéntico al original).

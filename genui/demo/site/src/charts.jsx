import { CHARTS } from "./results.js";

const number = (text) => Number(text.replaceAll(",", ""));

export function Chart({ name }) {
  const { caption, groups, max = 1 } = CHARTS[name];
  const pct = (x) => `${Math.min(100, Math.max(0, (x / max) * 100))}%`;
  return (
    <figure className="chart reveal">
      {groups.map((group, g) => (
        <div className="group" key={g}>
          {group.title && <p className="group-title">{group.title}</p>}
          {group.rows.map((row) => (
            <div className="row" key={row.label} title={`${row.label}: ${row.value}${row.sd ? ` ± ${row.sd}` : ""}`}>
              <span className="label">{row.label}</span>
              <span className="track">
                <span className={`bar ${row.tone}`} style={{ width: pct(number(row.value)) }} />
                {row.sd && number(row.sd) > 0 && (
                  <span className="whisker" style={{
                    left: pct(number(row.value) - number(row.sd)),
                    width: `calc(${pct(number(row.value) + number(row.sd))} - ${pct(number(row.value) - number(row.sd))})`,
                  }} />
                )}
              </span>
              <span className="value">{row.value}{row.sd && <small> ± {row.sd}</small>}</span>
            </div>
          ))}
        </div>
      ))}
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

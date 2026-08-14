export default function Nav({ active, onNavigate, theme, onToggleTheme }) {
  const links = [
    { id: 'memory-map', label: 'Memory Map' },
    { id: 'incident', label: 'Incident' },
    { id: 'blast-radius', label: 'Blast Radius' },
    { id: 'system', label: 'System' },
  ]

  return (
    <nav className="nav">
      <div className="container nav-inner">
        <button className="brand" onClick={() => onNavigate(null)}>
          <span className="brand-mark">mB</span>
          <span>memBrain</span>
          <span className="brand-tag">Agentic memory that can change safely</span>
        </button>
        <div className="nav-links">
          {links.map((l) => (
            <button
              key={l.id}
              className={`nav-link ${active === l.id ? 'active' : ''}`}
              onClick={() => onNavigate(l.id)}
            >
              {l.label}
            </button>
          ))}
          <button
            className="theme-toggle"
            onClick={onToggleTheme}
            aria-label="Toggle theme"
            title="Toggle theme"
          >
            {theme === 'dark' ? '☀' : '☾'}
          </button>
        </div>
      </div>
    </nav>
  )
}
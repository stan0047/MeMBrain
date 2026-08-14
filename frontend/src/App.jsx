import { useEffect, useState } from 'react'
import Nav from './components/Nav.jsx'
import Hero from './views/Hero.jsx'
import MemoryMap from './views/MemoryMap.jsx'
import Incident from './views/Incident.jsx'
import BlastRadius from './views/BlastRadius.jsx'
import System from './views/System.jsx'
import { api } from './lib/api.js'

const VIEWS = [
  { id: 'memory-map', label: 'Memory Map' },
  { id: 'incident', label: 'Incident' },
  { id: 'blast-radius', label: 'Blast Radius' },
  { id: 'system', label: 'System' },
]

function readView() {
  const hash = window.location.hash.replace(/^#\/?/, '')
  return VIEWS.some((v) => v.id === hash) ? hash : null
}

export default function App() {
  const [view, setView] = useState(readView())
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem('membrain-theme') || 'light'
    } catch {
      return 'light'
    }
  })
  const [health, setHealth] = useState(null)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem('membrain-theme', theme)
    } catch {
      /* ignore */
    }
  }, [theme])

  useEffect(() => {
    const onHash = () => setView(readView())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null))
  }, [])

  const navigate = (id) => {
    window.location.hash = id ? `/${id}` : '/'
  }

  let content
  if (view === 'memory-map') content = <MemoryMap />
  else if (view === 'incident') content = <Incident />
  else if (view === 'blast-radius') content = <BlastRadius />
  else if (view === 'system') content = <System />
  else content = <Hero onNavigate={navigate} health={health} />

  return (
    <div className="app-shell">
      <Nav
        active={view}
        onNavigate={navigate}
        theme={theme}
        onToggleTheme={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
      />
      <main className="main">
        <div className="container">{content}</div>
      </main>
      <footer className="footer">
        <div className="container footer-inner">
          <span>memBrain — Agentic Memory That Can Change Safely</span>
          <span className="mono">Belief → Decision → Action</span>
        </div>
      </footer>
    </div>
  )
}
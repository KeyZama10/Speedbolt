/**
 * frontend/src/components/Nav.js
 * Persistent Top Navigation Shell with 8 Route Links.
 */

export function TopNav({ activeRoute, onNavigate, isConnected = true }) {
  const navItems = [
    { path: '/', label: '🏠 Home' },
    { path: '/predict', label: '🎯 Predict' },
    { path: '/simulator', label: '🧪 Simulator' },
    { path: '/optimizer', label: '⚡ Optimizer' },
    { path: '/batch', label: '📦 Batch' },
    { path: '/analytics', label: '📊 Analytics' },
    { path: '/assistant', label: '🤖 Assistant' },
    { path: '/about', label: 'ℹ️ About' }
  ];

  return (
    <header className="header" style={{
      background: 'var(--aw-color-bg-header)',
      borderBottom: '2px solid var(--aw-color-accent-primary)',
      padding: '14px 32px',
      display: 'flex',
      justifyContent: 'space-between',
      alignItems: 'center',
      boxShadow: 'var(--aw-shadow-header)'
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '20px' }}>
        <div>
          <h1 style={{ fontSize: '20px', fontWeight: 900, color: 'var(--aw-color-text-main)', margin: 0, display: 'flex', alignItems: 'center', gap: '8px' }}>
            ⚡ AdaptWeld
          </h1>
          <p style={{ color: 'var(--aw-color-accent-primary)', fontSize: '11px', fontWeight: 600, margin: '2px 0 0 0' }}>
            Cobot Welding Intelligence
          </p>
        </div>

        <nav style={{ display: 'flex', gap: '6px', marginLeft: '12px' }}>
          {navItems.map(item => (
            <button
              key={item.path}
              onClick={() => onNavigate(item.path)}
              style={{
                background: activeRoute === item.path ? 'var(--aw-color-accent-primary)' : 'transparent',
                color: activeRoute === item.path ? '#0f172a' : 'var(--aw-color-text-muted)',
                border: 'none',
                padding: '7px 13px',
                borderRadius: 'var(--aw-radius-sm)',
                fontSize: '12px',
                fontWeight: 700,
                cursor: 'pointer',
                transition: 'all 0.2s'
              }}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </div>

      <div style={{
        background: 'rgba(56, 189, 248, 0.15)',
        color: 'var(--aw-color-accent-primary)',
        border: '1px solid var(--aw-color-accent-primary)',
        padding: '5px 12px',
        borderRadius: 'var(--aw-radius-pill)',
        fontSize: '11px',
        fontWeight: 700,
        display: 'flex',
        alignItems: 'center',
        gap: '6px'
      }}>
        <span style={{
          width: '7px',
          height: '7px',
          backgroundColor: isConnected ? 'var(--aw-color-pass)' : 'var(--aw-color-fail)',
          borderRadius: '50%',
          display: 'inline-block',
          boxShadow: isConnected ? '0 0 6px var(--aw-color-pass)' : '0 0 6px var(--aw-color-fail)'
        }}></span>
        {isConnected ? "FASTAPI REST API" : "OFFLINE"}
      </div>
    </header>
  );
}

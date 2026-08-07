/* ==========================================================================
   AdaptWeld Shared Component Library (Design Doc SOT)
   ========================================================================== */

// 1. Navigation Header
function Nav({ title = "⚡ AdaptWeld System Portal", subtitle = "Design Document SOT Implementation", isConnected = true }) {
  return (
    <header className="header" style={{
      background: 'var(--aw-color-bg-header)',
      borderBottom: '2px solid var(--aw-color-accent-primary)',
      padding: '18px 32px',
      display: 'flex',
      justifySpace: 'space-between',
      justifyContent: 'space-between',
      alignItems: 'center',
      boxShadow: 'var(--aw-shadow-header)'
    }}>
      <div>
        <h1 style={{ fontSize: 'var(--aw-font-size-h1)', fontWeight: 'var(--aw-font-weight-h1)', color: 'var(--aw-color-text-main)', display: 'flex', alignItems: 'center', gap: '10px' }}>
          {title}
        </h1>
        <p style={{ color: 'var(--aw-color-accent-primary)', fontSize: '13px', fontWeight: 600, marginTop: '4px' }}>
          {subtitle}
        </p>
      </div>
      <div style={{
        background: 'rgba(56, 189, 248, 0.15)',
        color: 'var(--aw-color-accent-primary)',
        border: '1px solid var(--aw-color-accent-primary)',
        padding: '6px 14px',
        borderRadius: 'var(--aw-radius-pill)',
        fontSize: '12px',
        fontWeight: 700,
        display: 'flex',
        alignItems: 'center',
        gap: '6px'
      }}>
        <span style={{
          width: '8px',
          height: '8px',
          backgroundColor: isConnected ? 'var(--aw-color-pass)' : 'var(--aw-color-fail)',
          borderRadius: '50%',
          display: 'inline-block',
          boxShadow: isConnected ? '0 0 8px var(--aw-color-pass)' : '0 0 8px var(--aw-color-fail)'
        }}></span>
        {isConnected ? "FASTAPI REST API (Port 8000)" : "OFFLINE / DISCONNECTED"}
      </div>
    </header>
  );
}

// 2. Card Container
function Card({ title, icon, children, style }) {
  return (
    <div className="card" style={{
      background: 'var(--aw-color-bg-surface)',
      borderRadius: 'var(--aw-radius-lg)',
      padding: 'var(--aw-space-2xl)',
      border: '1px solid var(--aw-color-border-medium)',
      boxShadow: 'var(--aw-shadow-card)',
      marginBottom: 'var(--aw-space-2xl)',
      ...style
    }}>
      {title && (
        <h2 style={{
          fontSize: 'var(--aw-font-size-h2)',
          fontWeight: 'var(--aw-font-weight-h2)',
          color: 'var(--aw-color-text-main)',
          marginBottom: 'var(--aw-space-lg)',
          display: 'flex',
          alignItems: 'center',
          gap: '8px'
        }}>
          {icon && <span>{icon}</span>}
          {title}
        </h2>
      )}
      {children}
    </div>
  );
}

// 3. Button Component
function Button({ label, onClick, variant = "primary", disabled = false, style }) {
  let baseStyle = {
    padding: '11px 18px',
    borderRadius: 'var(--aw-radius-md)',
    fontWeight: 800,
    fontSize: '13px',
    cursor: disabled ? 'not-allowed' : 'pointer',
    border: 'none',
    transition: 'all 0.2s',
    width: '100%'
  };

  if (variant === "primary") {
    baseStyle = { ...baseStyle, background: 'var(--aw-color-accent-primary)', color: '#0f172a' };
  } else if (variant === "demo-pass") {
    baseStyle = { ...baseStyle, background: 'var(--aw-color-pass-bg)', color: 'var(--aw-color-pass-text)', border: '1px solid var(--aw-color-pass)' };
  } else if (variant === "demo-fail") {
    baseStyle = { ...baseStyle, background: 'var(--aw-color-fail-bg)', color: 'var(--aw-color-fail-text)', border: '1px solid var(--aw-color-fail)' };
  } else if (variant === "secondary") {
    baseStyle = { ...baseStyle, background: 'var(--aw-color-bg-inner)', color: 'var(--aw-color-text-main)', border: '1px solid var(--aw-color-border-subtle)' };
  }

  return (
    <button style={{ ...baseStyle, opacity: disabled ? 0.6 : 1, ...style }} onClick={onClick} disabled={disabled}>
      {label}
    </button>
  );
}

// 4. Badge Component
function Badge({ type = "pass", text }) {
  let style = {
    padding: '12px 20px',
    borderRadius: 'var(--aw-radius-lg)',
    fontWeight: 900,
    fontSize: '22px',
    textAlign: 'center',
    display: 'block',
    letterSpacing: '1px'
  };

  if (type === "pass") {
    style = { ...style, background: 'var(--aw-color-pass-bg)', color: 'var(--aw-color-pass-text)', border: '2px solid var(--aw-color-pass)', boxShadow: 'var(--aw-shadow-glow-pass)' };
  } else if (type === "fail") {
    style = { ...style, background: 'var(--aw-color-fail-bg)', color: 'var(--aw-color-fail-text)', border: '2px solid var(--aw-color-fail)', boxShadow: 'var(--aw-shadow-glow-fail)' };
  } else if (type === "unreliable") {
    style = { ...style, background: 'var(--aw-color-warning-bg)', color: 'var(--aw-color-warning-text)', border: '2px solid var(--aw-color-warning)', fontSize: '18px', boxShadow: 'var(--aw-shadow-glow-warning)' };
  } else if (type === "wps") {
    style = { padding: '8px 14px', borderRadius: 'var(--aw-radius-md)', fontWeight: 800, fontSize: '13px', background: 'var(--aw-color-pass-bg)', color: 'var(--aw-color-pass-text)', border: '1px solid var(--aw-color-pass)', display: 'inline-block' };
  }

  return <div style={style}>{text}</div>;
}

// 5. Input Control Component
function Input({ label, value, onChange, type = "number", min, max, step, unit }) {
  return (
    <div style={{ marginBottom: 'var(--aw-space-md)' }}>
      <label style={{ display: 'block', fontSize: 'var(--aw-font-size-label)', fontWeight: 700, color: 'var(--aw-color-text-muted)', marginBottom: '4px', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
        {label} {unit && `(${unit})`}
      </label>
      <input
        type={type}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={onChange}
        style={{
          width: '100%',
          background: 'var(--aw-color-bg-inner)',
          border: '1px solid var(--aw-color-border-subtle)',
          color: 'var(--aw-color-text-main)',
          padding: '9px 12px',
          borderRadius: 'var(--aw-radius-md)',
          fontSize: '13px',
          fontWeight: 600,
          outline: 'none'
        }}
      />
    </div>
  );
}

// 6. Select Control Component
function Select({ label, value, onChange, options }) {
  return (
    <div style={{ marginBottom: 'var(--aw-space-md)' }}>
      <label style={{ display: 'block', fontSize: 'var(--aw-font-size-label)', fontWeight: 700, color: 'var(--aw-color-text-muted)', marginBottom: '4px', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
        {label}
      </label>
      <select
        value={value}
        onChange={onChange}
        style={{
          width: '100%',
          background: 'var(--aw-color-bg-inner)',
          border: '1px solid var(--aw-color-border-subtle)',
          color: 'var(--aw-color-text-main)',
          padding: '9px 12px',
          borderRadius: 'var(--aw-radius-md)',
          fontSize: '13px',
          fontWeight: 600,
          outline: 'none'
        }}
      >
        {options.map((opt, i) => (
          <option key={i} value={opt.value}>{opt.label}</option>
        ))}
      </select>
    </div>
  );
}

// 7. Tabs Component
function Tabs({ activeTab, onSelectTab, items }) {
  return (
    <div style={{ display: 'flex', gap: '8px', background: 'var(--aw-color-bg-inner)', padding: '6px', borderRadius: 'var(--aw-radius-lg)', border: '1px solid var(--aw-color-border-subtle)' }}>
      {items.map((tab) => (
        <button
          key={tab.id}
          onClick={() => onSelectTab(tab.id)}
          style={{
            background: activeTab === tab.id ? 'var(--aw-color-accent-primary)' : 'transparent',
            color: activeTab === tab.id ? '#0f172a' : 'var(--aw-color-text-muted)',
            border: 'none',
            padding: '8px 16px',
            borderRadius: 'var(--aw-radius-sm)',
            fontSize: '13px',
            fontWeight: 700,
            cursor: 'pointer',
            transition: 'all 0.2s'
          }}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

// 8. Stat Tile Component
function StatTile({ label, value, subtext, color = "var(--aw-color-accent-primary)" }) {
  return (
    <div style={{
      background: 'var(--aw-color-bg-inner)',
      border: '1px solid var(--aw-color-border-subtle)',
      padding: '14px',
      borderRadius: 'var(--aw-radius-md)',
      textAlign: 'center'
    }}>
      <div style={{ fontSize: 'var(--aw-font-size-label)', fontWeight: 700, color: 'var(--aw-color-text-muted)', textTransform: 'uppercase' }}>
        {label}
      </div>
      <div style={{ fontSize: '20px', fontWeight: 800, color: color, marginTop: '4px' }}>
        {value}
      </div>
      {subtext && (
        <div style={{ fontSize: '11px', color: 'var(--aw-color-text-muted)', marginTop: '2px' }}>
          {subtext}
        </div>
      )}
    </div>
  );
}

// 9. Alert Banner Component
function Banner({ type = "warning", title, message }) {
  const isWarn = type === "warning";
  return (
    <div style={{
      background: isWarn ? 'var(--aw-color-warning-bg)' : 'rgba(56, 189, 248, 0.15)',
      color: isWarn ? 'var(--aw-color-warning-text)' : 'var(--aw-color-accent-primary)',
      border: `2px solid ${isWarn ? 'var(--aw-color-warning)' : 'var(--aw-color-accent-primary)'}`,
      padding: '14px 18px',
      borderRadius: 'var(--aw-radius-lg)',
      fontWeight: 800,
      fontSize: '14px',
      marginBottom: '20px',
      boxShadow: isWarn ? 'var(--aw-shadow-glow-warning)' : 'none'
    }}>
      <div>{title}</div>
      {message && <div style={{ fontSize: '13px', fontWeight: 'normal', marginTop: '4px', color: '#fef08a' }}>{message}</div>}
    </div>
  );
}

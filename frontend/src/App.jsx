import { useEffect, useMemo, useState } from 'react'
import axios from 'axios'
import {
  Activity, ShieldCheck, AlertTriangle, Upload, Search, Zap,
  ArrowUpRight, ArrowDownRight, FileText, RefreshCw, ChevronRight
} from 'lucide-react'

const API = 'http://127.0.0.1:8000'
const money = n => new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 2 }).format(n || 0)

export default function App() {
  const [features, setFeatures] = useState([])
  const [values, setValues] = useState({})
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [health, setHealth] = useState(null)
  const [batch, setBatch] = useState(null)
  const [selectedCsv, setSelectedCsv] = useState('')
  const [uploadProgress, setUploadProgress] = useState(0)
  const [active, setActive] = useState('analyze')

  useEffect(() => {
    axios.get(`${API}/api/features`).then(r => {
      setFeatures(r.data.features)
      setValues(Object.fromEntries(r.data.features.map(f => [f, '0'])))
    }).catch(() => setError('Cannot reach the API. Start the FastAPI server first.'))
    axios.get(`${API}/api/health`).then(r => setHealth(r.data)).catch(() => {})
  }, [])

  const fraudRate = useMemo(() => history.length
    ? Math.round(history.filter(x => x.prediction === 'FRAUD').length / history.length * 100)
    : 0, [history])

  async function analyze(e) {
    e?.preventDefault()
    setBusy(true); setError(''); setBatch(null)
    try {
      const featuresObj = Object.fromEntries(features.map(f => [f, Number(values[f] || 0)]))
      const { data } = await axios.post(`${API}/api/predict`, { features: featuresObj })
      setResult(data)
      setHistory(old => [data, ...old].slice(0, 8))
    } catch (err) {
      setError(err.response?.data?.detail || 'Prediction failed. Check the API and input values.')
    } finally { setBusy(false) }
  }

  async function uploadCsv(file) {
    if (!file) return
    setBusy(true); setError(''); setResult(null); setBatch(null)
    setSelectedCsv(file.name); setUploadProgress(0)
    const form = new FormData(); form.append('file', file)
    try {
      const { data } = await axios.post(`${API}/api/predict/csv`, form, {
        onUploadProgress: event => {
          if (event.total) setUploadProgress(Math.round(event.loaded * 100 / event.total))
        }
      })
      setBatch(data)
      setHistory(old => [...data.results.slice(0, 8), ...old].slice(0, 8))
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'CSV analysis failed. Check the backend terminal.')
    } finally { setBusy(false) }
  }

  function loadSample() {
    const sample = { ...values }
    sample.Time = '50000'; sample.Amount = '1250'
    setValues(sample); setError('')
  }

  const pct = result ? (result.fraud_probability * 100).toFixed(2) : '0.00'

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><ShieldCheck size={22}/></div><div><b>ARGUS</b><small>FRAUD INTELLIGENCE</small></div></div>
      <div className="side-label">WORKSPACE</div>
      <button className={`nav-item ${active === 'analyze' ? 'selected' : ''}`} onClick={() => setActive('analyze')}><Activity size={17}/> Transaction analysis</button>
      <button className={`nav-item ${active === 'batch' ? 'selected' : ''}`} onClick={() => setActive('batch')}><FileText size={17}/> Batch screening</button>
      <div className="side-bottom"><div className="status-dot"/><div><b>Model operational</b><small>{health?.model || 'Connecting to model...'}</small></div></div>
    </aside>

    <main className="main">
      <header className="topbar"><div><span className="eyebrow">RISK OPERATIONS / OVERVIEW</span><h1>Fraud intelligence</h1></div><div className="top-right"><span className="live"><i/> LIVE API</span><div className="avatar">A</div></div></header>

      <section className="metrics">
        <Metric icon={<Activity/>} label="Transactions analyzed" value={history.length + (batch?.total || 0)} note="This session"/>
        <Metric icon={<AlertTriangle/>} label="Fraud flagged" value={history.filter(x => x.prediction === 'FRAUD').length + (batch?.fraud_count || 0)} note="Predicted fraud"/>
        <Metric icon={<ShieldCheck/>} label="Model threshold" value={health ? `${(health.threshold * 100).toFixed(2)}%` : '—'} note="Decision boundary"/>
        <Metric icon={<Zap/>} label="Detection engine" value="ONLINE" note="Tuned Random Forest" green/>
      </section>

      {error && <div className="error"><AlertTriangle size={17}/>{String(error)}</div>}

      <div className="content-grid">
        <section className="panel input-panel">
          <div className="panel-head"><div><span className="eyebrow">ANALYSIS ENGINE</span><h2>{active === 'batch' ? 'Batch screening' : 'Analyze a transaction'}</h2></div><span className="step">01 / INPUT</span></div>
          <div className="tabs"><button className={active === 'analyze' ? 'tab active' : 'tab'} onClick={() => setActive('analyze')}>Single transaction</button><button className={active === 'batch' ? 'tab active' : 'tab'} onClick={() => setActive('batch')}>CSV upload</button></div>
          {active === 'batch' ? <div className="upload-zone"><Upload size={28}/><h3>Screen a transaction dataset</h3><p>Upload a CSV containing Time, Amount and V1–V28 columns.</p><label className="primary-btn upload-btn">{busy ? `Uploading ${uploadProgress}%` : 'Choose CSV'}<input type="file" accept=".csv,text/csv" disabled={busy} onChange={e => { const file = e.target.files?.[0]; if (file) uploadCsv(file); e.target.value = '' }}/></label>{selectedCsv && <small className="selected-file">{busy ? `Processing ${selectedCsv}...` : `Selected: ${selectedCsv}`}</small>}<small>Keep the dataset's original feature columns. The Class target column is ignored.</small></div> :
          <form onSubmit={analyze}>
            <div className="form-intro"><p>Enter the 30 model features. For the PCA-transformed V1–V28 columns, use values from the same feature space as the training dataset.</p><button type="button" className="text-btn" onClick={loadSample}>Load neutral example</button></div>
            <div className="field-grid">{features.map(f => <label className="field" key={f}><span>{f}</span><input type="number" step="any" value={values[f] ?? '0'} onChange={e => setValues(v => ({...v, [f]: e.target.value}))}/></label>)}</div>
            <button className="primary-btn full" disabled={busy || !features.length}>{busy ? <><RefreshCw className="spin" size={16}/> Analyzing...</> : <><Search size={16}/> Analyze transaction <ChevronRight size={16}/></>}</button>
          </form>}
        </section>

        <section className="panel result-panel">
          <div className="panel-head"><div><span className="eyebrow">MODEL OUTPUT</span><h2>Risk assessment</h2></div><span className="step">02 / RESULT</span></div>
          {!result && !batch ? <div className="empty"><div className="empty-icon"><ShieldCheck size={30}/></div><h3>Awaiting transaction</h3><p>Run an analysis to see the model's prediction, fraud probability and feature-level explanation.</p></div> :
          result ? <div className="result-body">
            <div className={`verdict ${result.prediction === 'FRAUD' ? 'danger' : 'safe'}`}><div className="verdict-icon">{result.prediction === 'FRAUD' ? <AlertTriangle/> : <ShieldCheck/>}</div><div><span>CLASSIFICATION</span><h3>{result.prediction}</h3><small>{result.risk_level} RISK</small></div><b className="prob">{pct}%</b></div>
            <div className="prob-head"><span>Fraud probability</span><b>{pct}%</b></div><div className="progress"><div style={{width: `${Math.min(100, result.fraud_probability*100)}%`}}/></div>
            <div className="mini-info"><span>Decision threshold</span><b>{(result.threshold*100).toFixed(2)}%</b></div>
            <div className="explain-head"><h3>Top contributing features</h3><span>SHAP</span></div>
            {result.explanations?.length ? result.explanations.map(x => <div className="explain-row" key={x.feature}><div><b>{x.feature}</b><small>{x.direction === 'increases_fraud_risk' ? 'Pushes toward fraud' : 'Pushes away from fraud'}</small></div><strong className={x.contribution > 0 ? 'positive' : 'negative'}>{x.contribution > 0 ? '+' : ''}{x.contribution.toFixed(4)}</strong></div>) : <p className="muted">SHAP explanation unavailable for this prediction. Prediction itself is unaffected.</p>}
            <div className="model-foot">Powered by {result.model_name}</div>
          </div> :
          <div className="batch-result"><div className="batch-total">{batch.total}<small>Transactions screened</small></div><div className="batch-stats"><div><b className="danger-text">{batch.fraud_count}</b><small>Flagged fraud</small></div><div><b>{batch.legitimate_count}</b><small>Legitimate</small></div></div><div className="progress"><div style={{width:`${batch.total ? batch.fraud_count/batch.total*100 : 0}%`}}/></div><p className="muted">Batch complete. {batch.returned_count ?? batch.results.length} sample predictions are available in session history{batch.truncated ? '; the full dataset was screened, but only a preview is returned.' : '.'}</p><button className="text-btn" onClick={() => {setBatch(null);setActive('analyze')}}>Analyze another transaction</button></div>}
        </section>
      </div>

      <section className="panel history-panel"><div className="panel-head"><div><span className="eyebrow">SESSION ACTIVITY</span><h2>Recent predictions</h2></div><span className="step">{history.length} RECORDS</span></div>
        {!history.length ? <p className="muted history-empty">No predictions in this session yet.</p> : <div className="history-list">{history.map((h,i) => <div className="history-row" key={`${i}-${h.fraud_probability}`}><div className={`history-icon ${h.prediction === 'FRAUD' ? 'red' : 'green'}`}>{h.prediction === 'FRAUD' ? <AlertTriangle size={16}/> : <ShieldCheck size={16}/>}</div><div className="history-name"><b>{h.prediction}</b><small>{h.risk_level} risk · {h.model_name}</small></div><div className="history-score">{(h.fraud_probability*100).toFixed(2)}% <small>fraud probability</small></div><span className="history-time">Just now</span></div>)}</div>}
      </section>
      <footer>ARGUS FRAUD INTELLIGENCE <span>MODEL-ASSISTED SCREENING · NOT A FINAL FINANCIAL DECISION</span></footer>
    </main>
  </div>
}

function Metric({icon,label,value,note,green}) {
  return <div className="metric-card"><div className="metric-top"><span>{label}</span><i>{icon}</i></div><strong className={green ? 'green-text' : ''}>{value}</strong><small>{note}</small></div>
}

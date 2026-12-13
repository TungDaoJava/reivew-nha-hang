import { useEffect, useState } from 'react'

const ASPECTS = [
  ['khong_gian', 'Không gian'],
  ['gia', 'Giá'],
  ['chat_luong_mon', 'Chất lượng món'],
  ['phuc_vu', 'Phục vụ'],
]
const LABELS = {
  khong_de_cap: 'Không đề cập',
  tich_cuc: 'Tích cực',
  trung_tinh: 'Trung tính',
  tieu_cuc: 'Tiêu cực',
}
const SOURCES = { phobert: 'PhoBERT', llm: 'LLM', review: 'Cần kiểm duyệt' }
const BACKEND_DOWN =
  'Chưa kết nối được backend. Hãy chạy "python app/backend/main.py" và đợi model nạp xong (10-20 giây).'

async function api(path, options) {
  let res
  try {
    res = await fetch(path, options)
  } catch {
    throw new Error(BACKEND_DOWN)
  }
  if (res.status >= 502 && res.status <= 504) throw new Error(BACKEND_DOWN)
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    const detail = body && typeof body.detail === 'string' ? body.detail : `lỗi ${res.status}`
    throw new Error(`Backend trả về ${detail}`)
  }
  return body
}

function AspectTable({ aspects }) {
  return (
    <table className="aspects">
      <thead>
        <tr>
          <th>Khía cạnh</th>
          <th>Nhãn</th>
          <th>Nguồn</th>
          <th>Độ tin cậy</th>
        </tr>
      </thead>
      <tbody>
        {ASPECTS.map(([key, name]) => {
          const a = aspects[key]
          const review = a.source === 'review'
          return (
            <tr key={key} className={review ? 'review' : ''}>
              <td>{name}</td>
              <td className={review ? '' : `label ${a.label}`}>
                {review ? `Cần kiểm duyệt (gợi ý: ${LABELS[a.label]})` : LABELS[a.label]}
              </td>
              <td>{SOURCES[a.source]}</td>
              <td>{a.source === 'phobert' ? `${Math.round(a.confidence * 100)}%` : '—'}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

export default function App() {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [tab, setTab] = useState('recent')
  const [rows, setRows] = useState([])
  const [exported, setExported] = useState('')

  const loadRows = (which = tab) =>
    api(which === 'recent' ? '/api/results' : '/api/review-queue')
      .then(setRows)
      .catch((e) => setError(e.message))

  useEffect(() => {
    setError('')
    loadRows(tab)
  }, [tab])

  const analyze = async () => {
    setBusy(true)
    setError('')
    try {
      setResult(
        await api('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text }),
        }),
      )
      await loadRows()
    } catch (e) {
      setError(e.message)
    }
    setBusy(false)
  }

  const exportSeed = async () => {
    setError('')
    try {
      const r = await api('/api/export', { method: 'POST' })
      setExported(
        `Đã ghi ${r.written} dòng, bỏ ${r.skipped_google} dòng trùng dữ liệu Google` +
          (r.checked ? '' : ' (không tìm thấy dữ liệu Google để đối chiếu)'),
      )
    } catch (e) {
      setError(e.message)
    }
  }

  return (
    <main>
      <h1>Phân tích review nhà hàng</h1>
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Dán hoặc gõ một review tiếng Việt"
        rows={5}
        maxLength={5000}
      />
      <button onClick={analyze} disabled={busy || !text.trim()}>
        {busy ? 'Đang phân tích...' : 'Phân tích'}
      </button>
      {error && <p className="error">{error}</p>}

      {result && <AspectTable aspects={result.aspects} />}

      <div className="tabs">
        <button className={tab === 'recent' ? 'active' : ''} onClick={() => setTab('recent')}>
          Gần đây
        </button>
        <button className={tab === 'review' ? 'active' : ''} onClick={() => setTab('review')}>
          Cần kiểm duyệt
        </button>
        <button className="export" onClick={exportSeed}>
          Xuất seed.sql
        </button>
      </div>
      {exported && <p className="note">{exported}</p>}
      {rows.length === 0 && !error && <p className="note">Chưa có review nào.</p>}
      {rows.map((r) => (
        <section key={r.id} className="item">
          <p className="text">{r.text}</p>
          <AspectTable aspects={r.aspects} />
        </section>
      ))}
    </main>
  )
}

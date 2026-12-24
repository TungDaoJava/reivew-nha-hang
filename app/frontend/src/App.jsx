import { useEffect, useRef, useState } from 'react'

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
const LABEL_KEYS = Object.keys(LABELS) // vị trí trong mảng = mã nhãn 0 đến 3, trùng LABEL_CODES ở src/llm_hybrid/llm.py
const SOURCES = {
  phobert: 'PhoBERT',
  llm: 'LLM',
  review: 'Cần kiểm duyệt',
  nguoi_duyet: 'Người duyệt',
}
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

// Ô chờ duyệt ở tab "Cần kiểm duyệt": chọn nhãn (mặc định là gợi ý của PhoBERT) rồi bấm Lưu
function ReviewCell({ cell, onSave }) {
  const [code, setCode] = useState(LABEL_KEYS.indexOf(cell.label))
  const [saving, setSaving] = useState(false)
  const save = async () => {
    setSaving(true)
    await onSave(code)
    setSaving(false)
  }
  return (
    <div className="review-edit">
      <span>Gợi ý: {LABELS[cell.label]}</span>
      <select value={code} onChange={(e) => setCode(Number(e.target.value))} disabled={saving}>
        {LABEL_KEYS.map((k, i) => (
          <option key={k} value={i}>
            {LABELS[k]}
          </option>
        ))}
      </select>
      <button onClick={save} disabled={saving}>
        {saving ? 'Đang lưu...' : 'Lưu'}
      </button>
    </div>
  )
}

// onReview(aspect, code) chỉ truyền ở tab "Cần kiểm duyệt"; không có thì ô chờ duyệt chỉ hiện chữ
function AspectTable({ aspects, onReview }) {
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
                {review && onReview ? (
                  <ReviewCell cell={a} onSave={(code) => onReview(key, code)} />
                ) : review ? (
                  `Cần kiểm duyệt (gợi ý: ${LABELS[a.label]})`
                ) : (
                  LABELS[a.label]
                )}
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

const PAGE_SIZE = 10

export default function App() {
  const [restaurant, setRestaurant] = useState('')
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [tab, setTab] = useState('recent')
  const [search, setSearch] = useState('') // ô gõ lọc
  const [filter, setFilter] = useState('') // giá trị đã gửi lên backend
  const [page, setPage] = useState(1)
  const [data, setData] = useState({ items: [], total: 0 })
  const [names, setNames] = useState([])
  const [exported, setExported] = useState('')
  // chế độ xem đang hiển thị (tab, trang, bộ lọc), để biết phản hồi của reviewCell có còn khớp không
  const viewRef = useRef('')

  // stale() báo phản hồi này đã bị lần tải mới hơn thay thế
  const loadRows = (stale = () => false) => {
    const q = new URLSearchParams({ page, page_size: PAGE_SIZE, restaurant: filter })
    return api(`${tab === 'recent' ? '/api/results' : '/api/review-queue'}?${q}`)
      .then((d) => stale() || setData(d))
      .catch((e) => stale() || setError(e.message))
  }
  const loadNames = () =>
    api('/api/restaurants')
      .then((r) => setNames(r.map((x) => x.name)))
      .catch((e) => setError(e.message))

  useEffect(() => {
    viewRef.current = JSON.stringify([tab, page, filter])
    setError('')
    let stale = false
    loadRows(() => stale)
    return () => {
      stale = true
    }
  }, [tab, filter, page])

  useEffect(() => {
    loadNames()
  }, [])

  // gửi bộ lọc sau khi ngừng gõ 300 ms; Enter gửi ngay
  const applyFilter = (value) => {
    setFilter(value.trim())
    setPage(1)
  }
  useEffect(() => {
    const t = setTimeout(() => applyFilter(search), 300)
    return () => clearTimeout(t)
  }, [search])

  const changeTab = (t) => {
    setTab(t)
    setPage(1)
  }

  const analyze = async () => {
    setBusy(true)
    setError('')
    try {
      await api('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ restaurant, text }),
      })
      // thành công thì xoá form để nhập review kế tiếp; lỗi thì giữ nguyên những gì đã gõ.
      // Ô nào đã bị gõ tiếp trong lúc chờ thì giữ lại, không xoá chữ chưa được gửi.
      setRestaurant((cur) => (cur === restaurant ? '' : cur))
      setText((cur) => (cur === text ? '' : cur))
      loadNames()
      if (page === 1) await loadRows()
      else setPage(1)
    } catch (e) {
      setError(e.message)
    }
    setBusy(false)
  }

  // gán nhãn cho một ô chờ duyệt; lỗi thì báo lên đầu trang, ô vẫn giữ trong hàng đợi
  const reviewCell = async (id, aspect, label) => {
    setError('')
    // như loadRows: stale() báo tab, trang hoặc bộ lọc đã đổi từ lúc bấm Lưu thì bỏ phản hồi
    const view = JSON.stringify([tab, page, filter])
    const stale = () => viewRef.current !== view
    try {
      await api(`/api/results/${id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ aspect, label }),
      })
    } catch (e) {
      setError(e.message)
      return
    }
    try {
      const q = new URLSearchParams({ page, page_size: PAGE_SIZE, restaurant: filter })
      const d = await api(`/api/review-queue?${q}`)
      if (stale()) return
      // duyệt hết review cuối của trang thì lùi một trang
      if (d.items.length === 0 && page > 1) setPage(page - 1)
      else setData(d)
    } catch (e) {
      stale() || setError(e.message)
    }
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

  const pages = Math.max(1, Math.ceil(data.total / PAGE_SIZE))

  return (
    <main>
      <h1>Phân tích review nhà hàng</h1>
      <input
        className="restaurant-input"
        list="restaurant-names"
        value={restaurant}
        onChange={(e) => setRestaurant(e.target.value)}
        placeholder="Tên nhà hàng"
        maxLength={100}
      />
      <datalist id="restaurant-names">
        {names.map((n) => (
          <option key={n} value={n} />
        ))}
      </datalist>
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Dán hoặc gõ một review tiếng Việt"
        rows={5}
        maxLength={5000}
      />
      <div className="analyze-row">
        <button onClick={analyze} disabled={busy || !text.trim() || !restaurant.trim()}>
          {busy ? 'Đang phân tích...' : 'Phân tích'}
        </button>
        <span className="status" role="status" aria-live="polite">
          {busy && (
            <>
              <span className="spinner" aria-hidden="true" />
              <span className="sr-only">Đang phân tích review</span>
            </>
          )}
        </span>
      </div>
      {error && <p className="error">{error}</p>}

      <div className="tabs">
        <button className={tab === 'recent' ? 'active' : ''} onClick={() => changeTab('recent')}>
          Gần đây
        </button>
        <button className={tab === 'review' ? 'active' : ''} onClick={() => changeTab('review')}>
          Cần kiểm duyệt
        </button>
        <button className="export" onClick={exportSeed}>
          Xuất seed.sql
        </button>
      </div>
      <input
        className="filter"
        value={search}
        onChange={(e) => setSearch(e.target.value)}
        onKeyDown={(e) => e.key === 'Enter' && applyFilter(search)}
        placeholder="Lọc theo tên nhà hàng"
      />
      {exported && <p className="note">{exported}</p>}
      {data.items.length === 0 && !error && (
        <p className="note">
          {filter
            ? 'Không có review nào khớp bộ lọc.'
            : tab === 'review'
              ? 'Không có review nào cần kiểm duyệt.'
              : 'Chưa có review nào.'}
        </p>
      )}
      {data.items.map((r) => (
        <section key={r.id} className="item">
          <h3 className="restaurant">{r.restaurant}</h3>
          <p className="text">{r.text}</p>
          <AspectTable
            aspects={r.aspects}
            onReview={tab === 'review' ? (aspect, label) => reviewCell(r.id, aspect, label) : null}
          />
        </section>
      ))}
      {data.total > 0 && (
        <div className="pager">
          <button onClick={() => setPage(page - 1)} disabled={page <= 1}>
            Trước
          </button>
          <span>
            Trang {page}/{pages}
          </span>
          <button onClick={() => setPage(page + 1)} disabled={page >= pages}>
            Sau
          </button>
        </div>
      )}
    </main>
  )
}

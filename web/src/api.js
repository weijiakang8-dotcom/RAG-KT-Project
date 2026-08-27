import axios from 'axios'

const api = axios.create({ baseURL: '', timeout: 60000 })

export const getHealth = () => api.get('/health').then(r => r.data)
export const getOverview = () => api.get('/api/analytics/overview').then(r => r.data)
export const getAppointments = () => api.get('/api/analytics/appointments').then(r => r.data)
export const getFollowups = () => api.get('/api/analytics/followups').then(r => r.data)
export const getTreatments = () => api.get('/api/analytics/treatments').then(r => r.data)
export const getConversion = () => api.get('/api/analytics/conversion').then(r => r.data)
export const getLifecycle = () => api.get('/api/analytics/lifecycle').then(r => r.data)
export const getMonthly = () => api.get('/api/analytics/monthly').then(r => r.data)
export const runQuality = (body) => api.post('/api/quality/run', body).then(r => r.data)
export const fixQuality = () => api.post('/api/quality/fix').then(r => r.data)
export const getDatasets = () => api.get('/api/datasets').then(r => r.data)
export const getIngestList = () => api.get('/api/ingest/datasets').then(r => r.data)
export const ingestPreview = (file, entity) => {
  const fd = new FormData()
  fd.append('file', file)
  return api.post(`/api/ingest/preview?entity=${entity}`, fd).then(r => r.data)
}
export const ingestConfirm = (file, entity, datasetName, mapping) => {
  const fd = new FormData()
  fd.append('file', file)
  fd.append('entity', entity)
  fd.append('dataset_name', datasetName)
  fd.append('mapping_json', JSON.stringify(mapping))
  return api.post('/api/ingest/confirm', fd).then(r => r.data)
}
export const predictImage = (file) => {
  const fd = new FormData()
  fd.append('file', file)
  return api.post('/api/predict/image', fd).then(r => r.data)
}
export const explainIssue = (dataset, ruleId) =>
  api.post('/api/v1/llm/explain-issue', { dataset, rule_id: ruleId }).then(r => r.data)

export const ACCOUNTS = {
  admin: { role: '总览', pages: ['dashboard', 'health', 'assistant', 'agent', 'rag'], name: '管理者（总览）' },
  manager: { role: '管理者', pages: ['dashboard', 'health'], name: '机构管理者' },
  ops: { role: '运营/数据', pages: ['ingest', 'health', 'dashboard', 'agent', 'rag'], name: '运营/数据人员' },
  consultant: { role: '咨询师', pages: ['assistant', 'agent'], name: '咨询师/客服' },
  doctor: { role: '医生', pages: ['clinic'], name: '医生/专业人员' },
  tech: { role: '技术', pages: ['dashboard', 'health', 'assistant'], name: '技术人员' },
}
export const DEMO_PASSWORD = 'demo123'

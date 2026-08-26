import React, { useState, useRef } from 'react'
import { Card, Steps, Select, Upload, Button, Table, Tag, message, Alert, Space, Typography } from 'antd'
import { ingestPreview, ingestConfirm, getIngestList } from '../api.js'

const ENTITIES = {
  customers: '客户档案', appointments: '预约记录', consultations: '咨询记录',
  treatments: '治疗项目', follow_ups: '随访记录',
}
const cardStyle = { borderRadius: 12, border: '1px solid #E4E4E7', boxShadow: '0 1px 3px rgba(24,24,27,.04)' }

export default function Ingest() {
  const [entity, setEntity] = useState('customers')
  const [preview, setPreview] = useState(null)
  const [uploadFile, setUploadFile] = useState(null)
  const [mapping, setMapping] = useState({})
  const [done, setDone] = useState(null)
  const [list, setList] = useState([])
  const fileRef = useRef(null)

  const loadList = () => getIngestList().then(setList).catch(() => {})
  useState(() => { loadList() })

  const onFile = async (file) => {
    try {
      const p = await ingestPreview(file, entity)
      setPreview(p)
      setUploadFile(file)
      setMapping(p.suggested_mapping || {})
      setDone(null)
    } catch (e) { message.error('解析失败：' + e) }
    return false
  }

  const confirm = async () => {
    if (!preview || !uploadFile) return
    try {
      const r = await ingestConfirm(uploadFile, entity, '', mapping)
      setDone(r)
      message.success('接入完成')
      loadList()
    } catch (e) { message.error('接入失败：' + e) }
  }

  return (
    <div>
      <Card style={{ ...cardStyle, marginBottom: 14 }}>
        <Steps size="small" current={done ? 3 : preview ? 2 : 0}
          items={[{ title: '选择业务类型' }, { title: '上传文件' }, { title: '确认字段映射' }, { title: '接入完成' }]} />
        <Alert style={{ marginTop: 14 }} type="warning" showIcon
          message="上传前请对客户数据脱敏（去除姓名、身份证号等敏感信息）；数据仅保存在本机，不会上传到任何外部服务。" />
      </Card>

      <Card style={{ ...cardStyle, marginBottom: 14 }}>
        <Space size="large" wrap>
          <span style={{ color: '#52525B' }}>这份数据是什么？
            <Select style={{ width: 170, marginLeft: 6 }} value={entity} onChange={setEntity}
              options={Object.entries(ENTITIES).map(([k, v]) => ({ value: k, label: v }))} />
          </span>
          <Upload accept=".csv,.xlsx,.json,.parquet" beforeUpload={onFile} showUploadList={false}>
            <Button size="large">上传文件（csv / excel / json / parquet）</Button>
          </Upload>
        </Space>
      </Card>

      {preview && (
        <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>{`字段映射（自动识别，可手动调整）—— ${preview.rows} 行 × ${preview.columns.length} 列`}</span>}
          style={{ ...cardStyle, marginBottom: 14 }} styles={{ body: { paddingTop: 12 } }}>
          <Typography.Paragraph type="secondary" style={{ fontSize: 12 }}>
            平台已自动把常见列名（含中文）映射到标准字段，未识别列保留原名。
          </Typography.Paragraph>
          <Table size="small" pagination={false} dataSource={preview.columns.map((c, i) => ({ key: i, col: c }))}
            columns={[
              { title: '文件中的列', dataIndex: 'col', width: 200 },
              {
                title: '映射到标准字段', dataIndex: 'map', width: 220,
                render: (_, row) => (
                  <Select style={{ width: 200 }} value={mapping[row.col] || ''} onChange={v => setMapping(m => ({ ...m, [row.col]: v }))}
                    placeholder="（不映射）"
                    options={[{ value: '', label: '（不映射）' }, ...preview.schema.map(s => ({ value: s.column, label: s.column }))]} />
                ),
              },
              { title: '类型', dataIndex: 'type', width: 140, render: (_, row) => preview.schema.find(s => s.column === row.col)?.dtype || '-' },
              { title: '缺失', dataIndex: 'miss', width: 80, render: (_, row) => preview.schema.find(s => s.column === row.col)?.n_missing ?? 0 },
            ]} />
          <Button type="primary" size="large" style={{ marginTop: 16, background: '#18181B' }} onClick={confirm}>确认接入并保存</Button>
        </Card>
      )}

      {done && (
        <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>接入完成</span>}
          style={{ ...cardStyle, marginBottom: 14 }}>
          <Space direction="vertical">
            <Tag color="default">真实上传数据</Tag>
            <Typography.Text>数据集：{done.dataset_id}（{done.rows} 行）</Typography.Text>
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              已映射 {Object.keys(done.mapping || {}).length} 个字段 · 校验 {done.sha256?.slice(0, 12)}
            </Typography.Text>
            <Typography.Text type="secondary">下一步：到「数据体检中心」对这份数据做体检。</Typography.Text>
          </Space>
        </Card>
      )}

      <Card title={<span style={{ fontSize: 14, color: '#18181B' }}>已接入的数据</span>} style={cardStyle} styles={{ body: { paddingTop: 12 } }}>
        {list.length === 0 ? <Empty description="暂无接入数据" />
          : <Table size="small" rowKey="dataset_id" dataSource={list} pagination={false}
              columns={[
                { title: '数据集', dataIndex: 'dataset_id' },
                { title: '类型', dataIndex: 'entity_cn' },
                { title: '行数', dataIndex: 'rows' },
                { title: '映射字段', dataIndex: 'mapping', render: m => Object.keys(m || {}).length },
                { title: '上传时间', dataIndex: 'uploaded_at' },
              ]} />}
      </Card>
    </div>
  )
}

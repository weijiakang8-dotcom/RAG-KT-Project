import React, { useState } from 'react'
import { Card, Upload, Button, Space, Tag, message, Alert, Typography, Row, Col, Statistic } from 'antd'
import { UploadOutlined } from '@ant-design/icons'
import { predictImage } from '../api.js'

const BAND = {
  high: { color: '#EF4444', cn: '高风险', advice: '建议皮肤科会诊' },
  medium: { color: '#F59E0B', cn: '中风险', advice: '建议人工复核' },
  low: { color: '#10B981', cn: '低风险', advice: '常规流程' },
}

export default function Clinic() {
  const [img, setImg] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)

  const onFile = (file) => {
    setImg(file)
    setResult(null)
    setPreviewUrl(URL.createObjectURL(file))
    return false
  }

  const run = async () => {
    if (!img) return
    setBusy(true)
    try {
      const r = await predictImage(img)
      setResult(r)
    } catch (e) { message.error('预测失败：' + e) }
    setBusy(false)
  }

  return (
    <div>
      <Alert type="warning" showIcon style={{ borderRadius: 12, marginBottom: 16 }}
        message="本模块为皮肤镜域内验证案例：输出不构成诊断或治疗建议，必须由具备资质的专业人员复核。" />
      <Row gutter={[16, 16]}>
        <Col span={10}>
          <Card title="上传皮肤镜图像" style={{ borderRadius: 14, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}>
            <Upload accept=".jpg,.jpeg,.png" beforeUpload={onFile} showUploadList={false}>
              <Button icon={<UploadOutlined />} size="large">选择图像</Button>
            </Upload>
            {previewUrl && (
              <>
                <img src={previewUrl} alt="input" style={{ width: '100%', borderRadius: 12, marginTop: 14 }} />
                <Button type="primary" size="large" block loading={busy} style={{ marginTop: 14 }}
                  onClick={run}>评估风险</Button>
              </>
            )}
          </Card>
        </Col>
        <Col span={14}>
          {result ? (
            <Card style={{ borderRadius: 14, borderTop: `8px solid ${BAND[result.risk_level].color}`,
              boxShadow: '0 2px 10px rgba(22,40,62,.06)' }} styles={{ body: { padding: 28, textAlign: 'center' } }}>
              <div style={{ color: '#5B6B84', fontSize: 14 }}>恶性风险概率</div>
              <div style={{ fontSize: 64, fontWeight: 800, color: BAND[result.risk_level].color }}>
                {(result.probability * 100).toFixed(1)}%
              </div>
              <div style={{ fontSize: 18, fontWeight: 600, marginTop: 4 }}>
                风险档位：{BAND[result.risk_level].cn}
              </div>
              <div style={{ color: '#2563EB', marginTop: 10, fontSize: 15 }}>💡 {BAND[result.risk_level].advice}</div>
              <Typography.Paragraph type="secondary" style={{ marginTop: 16, fontSize: 12 }}>
                训练数据：公开皮肤镜数据集（演示）· 任何结果都需专业人员复核
              </Typography.Paragraph>
            </Card>
          ) : (
            <Card style={{ borderRadius: 14, height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}
              styles={{ body: { textAlign: 'center', color: '#9AA7BA' } }}>
              上传图像后点击「评估风险」查看结果
            </Card>
          )}
        </Col>
      </Row>
      <Card title="模型评估摘要（真实数据实验）" style={{ borderRadius: 14, marginTop: 16, boxShadow: '0 2px 10px rgba(22,40,62,.06)' }}>
        <Row gutter={16}>
          <Col span={6}><Statistic title="Test AUC" value={0.9552} valueStyle={{ color: '#10B981', fontWeight: 800 }} /></Col>
          <Col span={6}><Statistic title="PR-AUC" value={0.696} valueStyle={{ color: '#2563EB', fontWeight: 800 }} /></Col>
          <Col span={6}><Statistic title="F1（0.5 阈值）" value={0.64} valueStyle={{ color: '#8B5CF6', fontWeight: 800 }} /></Col>
          <Col span={6}><Statistic title="校准误差 ECE" value={0.096} valueStyle={{ color: '#F59E0B', fontWeight: 800 }} /></Col>
        </Row>
        <Typography.Paragraph type="secondary" style={{ fontSize: 12, marginTop: 12, marginBottom: 0 }}>
          3 seeds 均值（真实公开数据 DermaMNIST-C 修正版）；模型在临床照片上泛化失败（AUC≈0.52），仅适用于皮肤镜图像。
        </Typography.Paragraph>
      </Card>
    </div>
  )
}

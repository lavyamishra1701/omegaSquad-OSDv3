import { apiClient } from './api';
import { config } from '@/config';
import { mockIncidents } from '@/data/mockIncidents';

export interface DetectionUploadResponse {
  status: string;
  model_type?: string;
  confidence: number;
  anomalyPixels: number;
  estimatedArea: number;
  mask_url: string;
  centroid: { latitude: number; longitude: number };
}

export async function uploadAndDetectSpill(
  file: File,
  sceneLat = 18.74,
  sceneLon = 67.82
): Promise<DetectionUploadResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('scene_lat', String(sceneLat));
  formData.append('scene_lon', String(sceneLon));

  const baseUrl = (config.apiBaseUrl || 'http://127.0.0.1:8000/api/v1').replace(/\/$/, '');

  const res = await fetch(`${baseUrl}/detection/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Detection failed (${res.status}): ${errText}`);
  }

  return res.json();
}

export async function runSpillDetection(sceneId: string): Promise<any> {
  try {
    return await apiClient<any>(`/detection/run`, {
      method: 'POST',
      body: JSON.stringify({ sceneId }),
    });
  } catch {
    return { id: `det-new-${Date.now()}`, confidence: 0.9, sceneId };
  }
}

export async function getDetection(id: string): Promise<any | null> {
  try {
    return await apiClient<any>(`/detection/${id}`);
  } catch {
    const inc = mockIncidents.find((inc) => inc.detection?.id === id);
    return inc ? inc.detection : null;
  }
}

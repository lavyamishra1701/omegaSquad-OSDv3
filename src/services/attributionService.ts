import { apiClient } from './api';
import { config } from '@/config';
import { mockAttributionResult } from '@/data/mockAttribution';

export interface VesselCandidate {
  vessel_id: string;
  vessel_name: string;
  cpa_latitude: number;
  cpa_longitude: number;
  cpa_timestamp: string;
  min_distance_km: number;
  cpa_speed_knots: number;
  speed_drop_pct: number;
  heading_deg: number;
  ping_count: number;
  attribution_score: number;
  track: Array<{
    latitude: number;
    longitude: number;
    timestamp: string;
    speed: number;
  }>;
}

export interface AttributionResponse {
  spill_centroid: { latitude: number; longitude: number };
  search_radius_km: number;
  candidate_count: number;
  candidates: VesselCandidate[];
}

export async function fetchAttributionCandidates(
  spillLat = 18.74,
  spillLon = 67.82,
  radiusKm = 75.0
): Promise<AttributionResponse> {
  const params = new URLSearchParams({
    spill_lat: String(spillLat),
    spill_lon: String(spillLon),
    radius_km: String(radiusKm),
  });
  return apiClient<AttributionResponse>(`/attribution/candidates?${params.toString()}`);
}

export async function analyzeAttribution(
  incidentId: string,
  vesselId: string,
  spillLat = 18.74,
  spillLon = 67.82
): Promise<any> {
  if (config.isDemoMode) {
    return mockAttributionResult;
  }

  try {
    const data = await fetchAttributionCandidates(spillLat, spillLon);
    const matched =
      data.candidates.find((c) => c.vessel_id === vesselId) || data.candidates[0];

    if (!matched) {
      return mockAttributionResult;
    }

    return {
      ...mockAttributionResult,
      incidentId,
      vesselId: matched.vessel_id,
      vesselName: matched.vessel_name,
      overallScore: matched.attribution_score,
      confidence: matched.attribution_score,
      distanceKm: matched.min_distance_km,
      speedDropPct: matched.speed_drop_pct,
      cpaTimestamp: matched.cpa_timestamp,
      candidates: data.candidates,
    };
  } catch (err) {
    console.warn('Live attribution failed, falling back to demo data:', err);
    return mockAttributionResult;
  }
}

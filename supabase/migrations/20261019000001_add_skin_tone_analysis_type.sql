-- ==============================================================================
-- Migration: Add 'skin' and 'skin_tone' to analysis_results & media_assets
-- Date: 2026-10-19
-- ==============================================================================

-- 1. Update analysis_results_analysis_type_check to allow 'skin' and 'skin_tone'
ALTER TABLE public.analysis_results 
  DROP CONSTRAINT IF EXISTS analysis_results_analysis_type_check;

ALTER TABLE public.analysis_results 
  ADD CONSTRAINT analysis_results_analysis_type_check 
  CHECK (analysis_type IN ('face', 'body', 'full', 'skin', 'skin_tone'));

-- 2. Update media_assets_category_check to allow 'skin_tone' and 'skin_analysis'
ALTER TABLE public.media_assets 
  DROP CONSTRAINT IF EXISTS media_assets_category_check;

ALTER TABLE public.media_assets 
  ADD CONSTRAINT media_assets_category_check 
  CHECK (category IN ('profile', 'body_analysis', 'face_analysis', 'skin_tone', 'skin_analysis', 'wardrobe', 'try_on'));

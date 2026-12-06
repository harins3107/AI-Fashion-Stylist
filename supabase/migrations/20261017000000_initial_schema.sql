-- ==============================================================================
-- AI-Style Assistant - Supabase Initial Database Schema & Security Policies
-- Migration: 20261017000000_initial_schema.sql
-- ==============================================================================

-- 1. EXTENSIONS & UTILITIES
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Helper function to automatically update updated_at timestamps
CREATE OR REPLACE FUNCTION public.handle_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ==============================================================================
-- 2. CORE TABLES
-- ==============================================================================

-- A. PROFILES
CREATE TABLE IF NOT EXISTS public.profiles (
    id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    display_name TEXT,
    avatar_path TEXT,
    onboarding_completed BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE OR REPLACE TRIGGER update_profiles_updated_at
    BEFORE UPDATE ON public.profiles
    FOR EACH ROW EXECUTE FUNCTION public.handle_updated_at();

-- B. USER PREFERENCES
CREATE TABLE IF NOT EXISTS public.user_preferences (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL UNIQUE REFERENCES auth.users(id) ON DELETE CASCADE,
    preferred_styles TEXT[] NOT NULL DEFAULT '{}',
    favorite_colors TEXT[] NOT NULL DEFAULT '{}',
    clothing_sizes JSONB NOT NULL DEFAULT '{}'::jsonb,
    fit_preferences TEXT[] NOT NULL DEFAULT '{}',
    preferred_occasions TEXT[] NOT NULL DEFAULT '{}',
    preferred_seasons TEXT[] NOT NULL DEFAULT '{}',
    budget_tier TEXT NOT NULL DEFAULT 'mid',
    shopping_preferences JSONB NOT NULL DEFAULT '{}'::jsonb,
    accessibility_preferences JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE OR REPLACE TRIGGER update_user_preferences_updated_at
    BEFORE UPDATE ON public.user_preferences
    FOR EACH ROW EXECUTE FUNCTION public.handle_updated_at();

-- C. MEDIA ASSETS (File metadata; binary data stored in Supabase Storage)
CREATE TABLE IF NOT EXISTS public.media_assets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    bucket_name TEXT NOT NULL,
    object_path TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('profile', 'body_analysis', 'face_analysis', 'wardrobe', 'try_on')),
    mime_type TEXT NOT NULL,
    file_size BIGINT NOT NULL,
    width INTEGER,
    height INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_media_assets_user_id ON public.media_assets(user_id);
CREATE INDEX IF NOT EXISTS idx_media_assets_category ON public.media_assets(category);

-- D. ANALYSIS RESULTS (Face & Body CV pipeline outputs)
CREATE TABLE IF NOT EXISTS public.analysis_results (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    analysis_type TEXT NOT NULL CHECK (analysis_type IN ('face', 'body', 'full')),
    media_asset_id UUID REFERENCES public.media_assets(id) ON DELETE SET NULL,
    classification TEXT,
    measurements JSONB NOT NULL DEFAULT '{}'::jsonb,
    recommendations JSONB NOT NULL DEFAULT '{}'::jsonb,
    raw_output JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_version TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_analysis_results_user_id ON public.analysis_results(user_id);
CREATE INDEX IF NOT EXISTS idx_analysis_results_type ON public.analysis_results(analysis_type);

-- E. WARDROBE ITEMS
CREATE TABLE IF NOT EXISTS public.wardrobe_items (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    subcategory TEXT,
    media_asset_id UUID REFERENCES public.media_assets(id) ON DELETE SET NULL,
    colors TEXT[] NOT NULL DEFAULT '{}',
    brand TEXT,
    description TEXT,
    seasons TEXT[] NOT NULL DEFAULT '{}',
    occasions TEXT[] NOT NULL DEFAULT '{}',
    is_favorite BOOLEAN NOT NULL DEFAULT FALSE,
    purchase_info JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_wardrobe_items_user_id ON public.wardrobe_items(user_id);
CREATE INDEX IF NOT EXISTS idx_wardrobe_items_category ON public.wardrobe_items(category);

CREATE OR REPLACE TRIGGER update_wardrobe_items_updated_at
    BEFORE UPDATE ON public.wardrobe_items
    FOR EACH ROW EXECUTE FUNCTION public.handle_updated_at();

-- F. OUTFITS
CREATE TABLE IF NOT EXISTS public.outfits (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT,
    occasions TEXT[] NOT NULL DEFAULT '{}',
    seasons TEXT[] NOT NULL DEFAULT '{}',
    style_tags TEXT[] NOT NULL DEFAULT '{}',
    cover_media_asset_id UUID REFERENCES public.media_assets(id) ON DELETE SET NULL,
    is_favorite BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_outfits_user_id ON public.outfits(user_id);

CREATE OR REPLACE TRIGGER update_outfits_updated_at
    BEFORE UPDATE ON public.outfits
    FOR EACH ROW EXECUTE FUNCTION public.handle_updated_at();

-- G. OUTFIT ITEMS (Join Table connecting outfits and wardrobe items)
CREATE TABLE IF NOT EXISTS public.outfit_items (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    outfit_id UUID NOT NULL REFERENCES public.outfits(id) ON DELETE CASCADE,
    wardrobe_item_id UUID NOT NULL REFERENCES public.wardrobe_items(id) ON DELETE CASCADE,
    role TEXT,
    item_order INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT unique_outfit_wardrobe_item UNIQUE (outfit_id, wardrobe_item_id)
);

CREATE INDEX IF NOT EXISTS idx_outfit_items_outfit_id ON public.outfit_items(outfit_id);
CREATE INDEX IF NOT EXISTS idx_outfit_items_wardrobe_item_id ON public.outfit_items(wardrobe_item_id);

-- H. CONVERSATIONS
CREATE TABLE IF NOT EXISTS public.conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT 'Styling Consultation',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_conversations_user_id ON public.conversations(user_id);

CREATE OR REPLACE TRIGGER update_conversations_updated_at
    BEFORE UPDATE ON public.conversations
    FOR EACH ROW EXECUTE FUNCTION public.handle_updated_at();

-- I. CHAT MESSAGES
CREATE TABLE IF NOT EXISTS public.chat_messages (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES public.conversations(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation_id ON public.chat_messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_user_id ON public.chat_messages(user_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_created_at ON public.chat_messages(created_at ASC);

-- J. TRY-ON REQUESTS (Future Try-On Support)
CREATE TABLE IF NOT EXISTS public.try_on_requests (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    person_media_asset_id UUID REFERENCES public.media_assets(id) ON DELETE SET NULL,
    garment_media_asset_id UUID REFERENCES public.media_assets(id) ON DELETE SET NULL,
    wardrobe_item_id UUID REFERENCES public.wardrobe_items(id) ON DELETE SET NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
    result_media_asset_id UUID REFERENCES public.media_assets(id) ON DELETE SET NULL,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_try_on_requests_user_id ON public.try_on_requests(user_id);

CREATE OR REPLACE TRIGGER update_try_on_requests_updated_at
    BEFORE UPDATE ON public.try_on_requests
    FOR EACH ROW EXECUTE FUNCTION public.handle_updated_at();

-- ==============================================================================
-- 3. AUTOMATIC PROFILE & PREFERENCE CREATION ON AUTH SIGNUP
-- ==============================================================================

CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS TRIGGER AS $$
DECLARE
    user_display_name TEXT;
BEGIN
    user_display_name := COALESCE(
        NEW.raw_user_meta_data->>'full_name',
        NEW.raw_user_meta_data->>'display_name',
        NEW.raw_user_meta_data->>'name',
        SPLIT_PART(NEW.email, '@', 1)
    );

    -- 1. Initialize Profile
    INSERT INTO public.profiles (id, display_name, onboarding_completed)
    VALUES (NEW.id, user_display_name, FALSE)
    ON CONFLICT (id) DO NOTHING;

    -- 2. Initialize Default Preferences
    INSERT INTO public.user_preferences (user_id)
    VALUES (NEW.id)
    ON CONFLICT (user_id) DO NOTHING;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- Attach trigger to auth.users
DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
CREATE TRIGGER on_auth_user_created
    AFTER INSERT ON auth.users
    FOR EACH ROW EXECUTE FUNCTION public.handle_new_user();

-- ==============================================================================
-- 4. ROW LEVEL SECURITY (RLS) POLICIES
-- ==============================================================================

-- Enable RLS on every table
ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.user_preferences ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.media_assets ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analysis_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.wardrobe_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.outfits ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.outfit_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.chat_messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.try_on_requests ENABLE ROW LEVEL SECURITY;

-- ------------------------------------------------------------------------------
-- A. PROFILES POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own profile" ON public.profiles;
CREATE POLICY "Users can view own profile"
    ON public.profiles FOR SELECT
    USING (auth.uid() = id);

DROP POLICY IF EXISTS "Users can insert own profile" ON public.profiles;
CREATE POLICY "Users can insert own profile"
    ON public.profiles FOR INSERT
    WITH CHECK (auth.uid() = id);

DROP POLICY IF EXISTS "Users can update own profile" ON public.profiles;
CREATE POLICY "Users can update own profile"
    ON public.profiles FOR UPDATE
    USING (auth.uid() = id)
    WITH CHECK (auth.uid() = id);

DROP POLICY IF EXISTS "Users can delete own profile" ON public.profiles;
CREATE POLICY "Users can delete own profile"
    ON public.profiles FOR DELETE
    USING (auth.uid() = id);

-- ------------------------------------------------------------------------------
-- B. USER PREFERENCES POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own preferences" ON public.user_preferences;
CREATE POLICY "Users can view own preferences"
    ON public.user_preferences FOR SELECT
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own preferences" ON public.user_preferences;
CREATE POLICY "Users can insert own preferences"
    ON public.user_preferences FOR INSERT
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can update own preferences" ON public.user_preferences;
CREATE POLICY "Users can update own preferences"
    ON public.user_preferences FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can delete own preferences" ON public.user_preferences;
CREATE POLICY "Users can delete own preferences"
    ON public.user_preferences FOR DELETE
    USING (auth.uid() = user_id);

-- ------------------------------------------------------------------------------
-- C. MEDIA ASSETS POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own media assets" ON public.media_assets;
CREATE POLICY "Users can view own media assets"
    ON public.media_assets FOR SELECT
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own media assets" ON public.media_assets;
CREATE POLICY "Users can insert own media assets"
    ON public.media_assets FOR INSERT
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can update own media assets" ON public.media_assets;
CREATE POLICY "Users can update own media assets"
    ON public.media_assets FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can delete own media assets" ON public.media_assets;
CREATE POLICY "Users can delete own media assets"
    ON public.media_assets FOR DELETE
    USING (auth.uid() = user_id);

-- ------------------------------------------------------------------------------
-- D. ANALYSIS RESULTS POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own analysis results" ON public.analysis_results;
CREATE POLICY "Users can view own analysis results"
    ON public.analysis_results FOR SELECT
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own analysis results" ON public.analysis_results;
CREATE POLICY "Users can insert own analysis results"
    ON public.analysis_results FOR INSERT
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can update own analysis results" ON public.analysis_results;
CREATE POLICY "Users can update own analysis results"
    ON public.analysis_results FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can delete own analysis results" ON public.analysis_results;
CREATE POLICY "Users can delete own analysis results"
    ON public.analysis_results FOR DELETE
    USING (auth.uid() = user_id);

-- ------------------------------------------------------------------------------
-- E. WARDROBE ITEMS POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own wardrobe items" ON public.wardrobe_items;
CREATE POLICY "Users can view own wardrobe items"
    ON public.wardrobe_items FOR SELECT
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own wardrobe items" ON public.wardrobe_items;
CREATE POLICY "Users can insert own wardrobe items"
    ON public.wardrobe_items FOR INSERT
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can update own wardrobe items" ON public.wardrobe_items;
CREATE POLICY "Users can update own wardrobe items"
    ON public.wardrobe_items FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can delete own wardrobe items" ON public.wardrobe_items;
CREATE POLICY "Users can delete own wardrobe items"
    ON public.wardrobe_items FOR DELETE
    USING (auth.uid() = user_id);

-- ------------------------------------------------------------------------------
-- F. OUTFITS POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own outfits" ON public.outfits;
CREATE POLICY "Users can view own outfits"
    ON public.outfits FOR SELECT
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own outfits" ON public.outfits;
CREATE POLICY "Users can insert own outfits"
    ON public.outfits FOR INSERT
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can update own outfits" ON public.outfits;
CREATE POLICY "Users can update own outfits"
    ON public.outfits FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can delete own outfits" ON public.outfits;
CREATE POLICY "Users can delete own outfits"
    ON public.outfits FOR DELETE
    USING (auth.uid() = user_id);

-- ------------------------------------------------------------------------------
-- G. OUTFIT ITEMS POLICIES
-- Enforces that the outfit AND the wardrobe item both belong to auth.uid()
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own outfit items" ON public.outfit_items;
CREATE POLICY "Users can view own outfit items"
    ON public.outfit_items FOR SELECT
    USING (
        EXISTS (
            SELECT 1 FROM public.outfits o
            WHERE o.id = outfit_items.outfit_id
              AND o.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS "Users can insert own outfit items" ON public.outfit_items;
CREATE POLICY "Users can insert own outfit items"
    ON public.outfit_items FOR INSERT
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM public.outfits o
            WHERE o.id = outfit_items.outfit_id
              AND o.user_id = auth.uid()
        )
        AND
        EXISTS (
            SELECT 1 FROM public.wardrobe_items w
            WHERE w.id = outfit_items.wardrobe_item_id
              AND w.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS "Users can update own outfit items" ON public.outfit_items;
CREATE POLICY "Users can update own outfit items"
    ON public.outfit_items FOR UPDATE
    USING (
        EXISTS (
            SELECT 1 FROM public.outfits o
            WHERE o.id = outfit_items.outfit_id
              AND o.user_id = auth.uid()
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM public.outfits o
            WHERE o.id = outfit_items.outfit_id
              AND o.user_id = auth.uid()
        )
        AND
        EXISTS (
            SELECT 1 FROM public.wardrobe_items w
            WHERE w.id = outfit_items.wardrobe_item_id
              AND w.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS "Users can delete own outfit items" ON public.outfit_items;
CREATE POLICY "Users can delete own outfit items"
    ON public.outfit_items FOR DELETE
    USING (
        EXISTS (
            SELECT 1 FROM public.outfits o
            WHERE o.id = outfit_items.outfit_id
              AND o.user_id = auth.uid()
        )
    );

-- ------------------------------------------------------------------------------
-- H. CONVERSATIONS POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own conversations" ON public.conversations;
CREATE POLICY "Users can view own conversations"
    ON public.conversations FOR SELECT
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own conversations" ON public.conversations;
CREATE POLICY "Users can insert own conversations"
    ON public.conversations FOR INSERT
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can update own conversations" ON public.conversations;
CREATE POLICY "Users can update own conversations"
    ON public.conversations FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can delete own conversations" ON public.conversations;
CREATE POLICY "Users can delete own conversations"
    ON public.conversations FOR DELETE
    USING (auth.uid() = user_id);

-- ------------------------------------------------------------------------------
-- I. CHAT MESSAGES POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own chat messages" ON public.chat_messages;
CREATE POLICY "Users can view own chat messages"
    ON public.chat_messages FOR SELECT
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.conversations c
            WHERE c.id = chat_messages.conversation_id
              AND c.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS "Users can insert own chat messages" ON public.chat_messages;
CREATE POLICY "Users can insert own chat messages"
    ON public.chat_messages FOR INSERT
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.conversations c
            WHERE c.id = chat_messages.conversation_id
              AND c.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS "Users can update own chat messages" ON public.chat_messages;
CREATE POLICY "Users can update own chat messages"
    ON public.chat_messages FOR UPDATE
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.conversations c
            WHERE c.id = chat_messages.conversation_id
              AND c.user_id = auth.uid()
        )
    )
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.conversations c
            WHERE c.id = chat_messages.conversation_id
              AND c.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS "Users can delete own chat messages" ON public.chat_messages;
CREATE POLICY "Users can delete own chat messages"
    ON public.chat_messages FOR DELETE
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.conversations c
            WHERE c.id = chat_messages.conversation_id
              AND c.user_id = auth.uid()
        )
    );

-- ------------------------------------------------------------------------------
-- J. TRY-ON REQUESTS POLICIES
-- ------------------------------------------------------------------------------
DROP POLICY IF EXISTS "Users can view own try-on requests" ON public.try_on_requests;
CREATE POLICY "Users can view own try-on requests"
    ON public.try_on_requests FOR SELECT
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own try-on requests" ON public.try_on_requests;
CREATE POLICY "Users can insert own try-on requests"
    ON public.try_on_requests FOR INSERT
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can update own try-on requests" ON public.try_on_requests;
CREATE POLICY "Users can update own try-on requests"
    ON public.try_on_requests FOR UPDATE
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can delete own try-on requests" ON public.try_on_requests;
CREATE POLICY "Users can delete own try-on requests"
    ON public.try_on_requests FOR DELETE
    USING (auth.uid() = user_id);

-- ==============================================================================
-- 5. STORAGE BUCKETS SETUP & STORAGE RLS POLICIES
-- ==============================================================================

-- Create the 5 private buckets if they don't already exist
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES 
    ('profile-images', 'profile-images', FALSE, 5242880, ARRAY['image/jpeg', 'image/png', 'image/webp']),
    ('body-analysis-uploads', 'body-analysis-uploads', FALSE, 15728640, ARRAY['image/jpeg', 'image/png', 'image/webp']),
    ('face-analysis-uploads', 'face-analysis-uploads', FALSE, 15728640, ARRAY['image/jpeg', 'image/png', 'image/webp']),
    ('wardrobe-images', 'wardrobe-images', FALSE, 10485760, ARRAY['image/jpeg', 'image/png', 'image/webp']),
    ('try-on-images', 'try-on-images', FALSE, 15728640, ARRAY['image/jpeg', 'image/png', 'image/webp'])
ON CONFLICT (id) DO UPDATE SET
    public = FALSE,
    file_size_limit = EXCLUDED.file_size_limit,
    allowed_mime_types = EXCLUDED.allowed_mime_types;

-- Storage RLS on storage.objects:
-- Files are stored under paths prefixed with the user's UUID: `<user_id>/<filename>`

DROP POLICY IF EXISTS "Users can upload their own private files" ON storage.objects;
CREATE POLICY "Users can upload their own private files"
    ON storage.objects FOR INSERT
    TO authenticated
    WITH CHECK (
        bucket_id IN ('profile-images', 'body-analysis-uploads', 'face-analysis-uploads', 'wardrobe-images', 'try-on-images')
        AND (storage.foldername(name))[1] = auth.uid()::text
    );

DROP POLICY IF EXISTS "Users can view their own private files" ON storage.objects;
CREATE POLICY "Users can view their own private files"
    ON storage.objects FOR SELECT
    TO authenticated
    USING (
        bucket_id IN ('profile-images', 'body-analysis-uploads', 'face-analysis-uploads', 'wardrobe-images', 'try-on-images')
        AND (storage.foldername(name))[1] = auth.uid()::text
    );

DROP POLICY IF EXISTS "Users can update their own private files" ON storage.objects;
CREATE POLICY "Users can update their own private files"
    ON storage.objects FOR UPDATE
    TO authenticated
    USING (
        bucket_id IN ('profile-images', 'body-analysis-uploads', 'face-analysis-uploads', 'wardrobe-images', 'try-on-images')
        AND (storage.foldername(name))[1] = auth.uid()::text
    )
    WITH CHECK (
        bucket_id IN ('profile-images', 'body-analysis-uploads', 'face-analysis-uploads', 'wardrobe-images', 'try-on-images')
        AND (storage.foldername(name))[1] = auth.uid()::text
    );

DROP POLICY IF EXISTS "Users can delete their own private files" ON storage.objects;
CREATE POLICY "Users can delete own private files"
    ON storage.objects FOR DELETE
    TO authenticated
    USING (
        bucket_id IN ('profile-images', 'body-analysis-uploads', 'face-analysis-uploads', 'wardrobe-images', 'try-on-images')
        AND (storage.foldername(name))[1] = auth.uid()::text
    );

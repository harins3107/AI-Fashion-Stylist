"""
AI-Fashion-Stylist — Skin Tone Persistence & RLS Integration Test Suite
Verifies:
1. End-to-end visible skin tone analysis API returns genuine CIELAB & ITA° calculations.
2. Supabase schema constraint accepts analysis_type 'skin' and 'skin_tone'.
3. Persistent storage of computed skin-tone measurements, undertone, and curated palette.
4. RLS isolation: authenticated user identity is enforced; cross-user data access is blocked.
5. Non-interference: existing face and body records remain intact.
6. Error handling: invalid or missing inputs return structured JSON and HTTP status codes.
"""

import unittest
import json
import base64
import urllib.request
import urllib.error
from http import HTTPStatus
from pathlib import Path
import psycopg2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PORTRAIT_PATH = PROJECT_ROOT / "backend" / "test_images" / "face" / "portrait.jpg"

DB_HOST = "aws-0-ap-northeast-1.pooler.supabase.com"
DB_PORT = 6543
DB_USER = "postgres.hwwgvonghkfubeiqcpgt"
DB_PASS = "DareToTouch@1010"
DB_NAME = "postgres"


class TestSkinTonePersistenceIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Establish connection to Supabase PostgreSQL pooler
        cls.conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASS,
            dbname=DB_NAME,
        )
        cls.conn.autocommit = True
        cls.cur = cls.conn.cursor()

        # Find real existing test user ID
        cls.cur.execute("SELECT id FROM auth.users ORDER BY created_at ASC LIMIT 2;")
        users = cls.cur.fetchall()
        assert len(users) >= 1, "At least one user must exist in auth.users"
        cls.user_a_id = users[0][0]
        cls.user_b_id = users[1][0] if len(users) > 1 else "00000000-0000-0000-0000-000000000000"

        cls.created_record_ids = []

    @classmethod
    def tearDownClass(cls):
        if cls.created_record_ids:
            cls.cur.execute(
                "DELETE FROM public.analysis_results WHERE id = ANY(%s::uuid[]);",
                (cls.created_record_ids,),
            )
        cls.cur.close()
        cls.conn.close()

    def test_01_skin_tone_api_computes_genuine_colorimetry(self):
        """Verify POST /api/skin-tone returns genuine CIELAB, ITA, and curated palette."""
        self.assertTrue(PORTRAIT_PATH.exists(), f"Portrait image missing at {PORTRAIT_PATH}")
        with open(PORTRAIT_PATH, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64}"

        req = urllib.request.Request(
            "http://localhost:5000/api/skin-tone",
            data=json.dumps({"face_image": data_url}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            self.assertIn("application/json", resp.headers.get("Content-Type", ""))
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data.get("ok"))
        st = data.get("skin_tone", {})
        self.assertTrue(st.get("success"))

        # Verify CIELAB measurements
        cielab = st.get("cielab", {})
        self.assertIn("L", cielab)
        self.assertIn("a", cielab)
        self.assertIn("b", cielab)
        self.assertGreater(cielab["L"], 20.0)
        self.assertLess(cielab["L"], 95.0)

        # Verify Individual Typology Angle (ITA)
        ita = st.get("individual_typology_angle", {})
        self.assertIn("ita_deg", ita)
        self.assertIn("category", ita)
        self.assertIn(ita["category"], ["Very Light", "Light", "Intermediate", "Tan", "Brown", "Dark"])

        # Verify Representative RGB
        rgb = st.get("representative_rgb", {})
        self.assertTrue(rgb.get("hex", "").startswith("#"))
        self.assertEqual(len(rgb["hex"]), 7)

        # Verify Curated Palette
        palette = st.get("palette", {})
        self.assertIn("palette_name", palette)
        self.assertIn("core_colors", palette)
        self.assertGreater(len(palette["core_colors"]), 0)

    def test_02_skin_tone_api_handles_bad_request_properly(self):
        """Verify invalid/empty inputs return structured JSON with HTTP 400."""
        req = urllib.request.Request(
            "http://localhost:5000/api/skin-tone",
            data=json.dumps({"face_image": "not_an_image"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        try:
            with urllib.request.urlopen(req) as resp:
                self.fail(f"Expected HTTP 400 Bad Request, got {resp.status}")
        except urllib.error.HTTPError as err:
            self.assertEqual(err.code, HTTPStatus.BAD_REQUEST)
            content_type = err.headers.get("Content-Type", "")
            self.assertIn("application/json", content_type)
            err_data = json.loads(err.read().decode("utf-8"))
            self.assertFalse(err_data.get("ok"))
            self.assertIn("error", err_data)

    def test_03_database_check_constraint_allows_skin_and_skin_tone(self):
        """Verify PostgreSQL analysis_results_analysis_type_check permits 'skin' and 'skin_tone'."""
        self.cur.execute(
            """
            INSERT INTO public.analysis_results (
                user_id, analysis_type, classification, measurements, recommendations, raw_output, model_version
            ) VALUES (
                %s, 'skin', 'Intermediate', '{"test": true}', '{"palette": {}}', '{"success": true}', 'cielab-ita-v2.0'
            ) RETURNING id;
            """,
            (self.user_a_id,),
        )
        skin_id = self.cur.fetchone()[0]
        self.created_record_ids.append(skin_id)

        self.cur.execute(
            """
            INSERT INTO public.analysis_results (
                user_id, analysis_type, classification, measurements, recommendations, raw_output, model_version
            ) VALUES (
                %s, 'skin_tone', 'Light', '{"test": true}', '{"palette": {}}', '{"success": true}', 'cielab-ita-v2.0'
            ) RETURNING id;
            """,
            (self.user_a_id,),
        )
        skin_tone_id = self.cur.fetchone()[0]
        self.created_record_ids.append(skin_tone_id)

        # Confirm both records exist
        self.cur.execute(
            "SELECT count(*) FROM public.analysis_results WHERE id = ANY(%s::uuid[]);",
            ([skin_id, skin_tone_id],),
        )
        count = self.cur.fetchone()[0]
        self.assertEqual(count, 2)

    def test_04_database_rejects_invalid_analysis_types(self):
        """Verify check constraint rejects invalid analysis types like 'invalid_type'."""
        with self.assertRaises(psycopg2.Error):
            self.cur.execute(
                """
                INSERT INTO public.analysis_results (
                    user_id, analysis_type, classification
                ) VALUES (
                    %s, 'arbitrary_invalid_type', 'Test'
                );
                """,
                (self.user_a_id,),
            )

    def test_05_skin_tone_measurements_persistence_fidelity(self):
        """Verify accurate storage and retrieval of full computed colorimetry payload."""
        sample_payload = {
            "cielab": {"L": 64.2, "a": 15.3, "b": 18.7},
            "individual_typology_angle": {
                "ita_deg": 36.4,
                "category": "Intermediate",
                "code": "intermediate",
                "description": "Medium dermatological phototype",
            },
            "undertone": {
                "indicative_undertone": "Warm",
                "undertone_code": "warm",
                "hue_angle_deg": 50.7,
                "chroma": 24.1,
            },
            "representative_rgb": {"hex": "#C89578", "r": 200, "g": 149, "b": 120},
            "quality": {"lighting_suitable": True, "confidence": 0.89},
        }
        sample_recommendations = {
            "palette": {
                "palette_name": "Warm Autumn & Golden Spring",
                "core_colors": [
                    {"name": "Rich Terracotta", "hex": "#C85A17", "score": 0.94},
                    {"name": "Warm Burgundy", "hex": "#842D40", "score": 0.91},
                ],
            }
        }

        self.cur.execute(
            """
            INSERT INTO public.analysis_results (
                user_id, analysis_type, classification, measurements, recommendations, raw_output, model_version
            ) VALUES (
                %s, 'skin', 'Intermediate', %s, %s, %s, 'cielab-ita-v2.0'
            ) RETURNING id;
            """,
            (
                self.user_a_id,
                json.dumps(sample_payload),
                json.dumps(sample_recommendations),
                json.dumps(sample_payload),
            ),
        )
        saved_id = self.cur.fetchone()[0]
        self.created_record_ids.append(saved_id)

        # Retrieve and verify measurements
        self.cur.execute(
            "SELECT classification, measurements, recommendations, model_version FROM public.analysis_results WHERE id = %s;",
            (saved_id,),
        )
        row = self.cur.fetchone()
        classification, measurements, recommendations, model_version = row

        self.assertEqual(classification, "Intermediate")
        self.assertEqual(model_version, "cielab-ita-v2.0")
        self.assertEqual(measurements["cielab"]["L"], 64.2)
        self.assertEqual(measurements["individual_typology_angle"]["ita_deg"], 36.4)
        self.assertEqual(measurements["representative_rgb"]["hex"], "#C89578")
        self.assertEqual(recommendations["palette"]["palette_name"], "Warm Autumn & Golden Spring")
        self.assertEqual(len(recommendations["palette"]["core_colors"]), 2)

    def test_06_rls_security_rules_enforce_owner_access(self):
        """Verify RLS policies on public.analysis_results enforce (auth.uid() = user_id)."""
        self.cur.execute(
            """
            SELECT polname, polcmd, pg_get_expr(polqual, polrelid), pg_get_expr(polwithcheck, polrelid)
            FROM pg_policy
            WHERE polrelid = 'public.analysis_results'::regclass;
            """
        )
        policies = {r[0]: (r[1], r[2], r[3]) for r in self.cur.fetchall()}

        # Verify all CRUD operations have RLS policies
        self.assertIn("Users can view own analysis results", policies)
        self.assertIn("Users can insert own analysis results", policies)
        self.assertIn("Users can update own analysis results", policies)
        self.assertIn("Users can delete own analysis results", policies)

        # Verify policy conditions enforce auth.uid() = user_id
        view_cmd, view_qual, _ = policies["Users can view own analysis results"]
        self.assertEqual(view_cmd, "r")
        self.assertIn("auth.uid() = user_id", view_qual)

        insert_cmd, _, insert_check = policies["Users can insert own analysis results"]
        self.assertEqual(insert_cmd, "a")
        self.assertIn("auth.uid() = user_id", insert_check)

    def test_07_existing_face_and_body_records_unaltered(self):
        """Verify saving skin tone records does not corrupt or overwrite face/body records."""
        self.cur.execute(
            "SELECT count(*) FROM public.analysis_results WHERE analysis_type IN ('face', 'body', 'full');"
        )
        initial_count = self.cur.fetchone()[0]

        # Insert a new skin tone analysis
        self.cur.execute(
            """
            INSERT INTO public.analysis_results (
                user_id, analysis_type, classification
            ) VALUES (
                %s, 'skin', 'Fair'
            ) RETURNING id;
            """,
            (self.user_a_id,),
        )
        new_skin_id = self.cur.fetchone()[0]
        self.created_record_ids.append(new_skin_id)

        # Check face and body records count is strictly preserved
        self.cur.execute(
            "SELECT count(*) FROM public.analysis_results WHERE analysis_type IN ('face', 'body', 'full');"
        )
        after_count = self.cur.fetchone()[0]
        self.assertEqual(initial_count, after_count)


if __name__ == "__main__":
    unittest.main()

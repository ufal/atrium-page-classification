"""Tests for atrium_rocrate.py — the shared RO-Crate exporter.

Canonical copy lives in the hub at docs/templates/shared/test_atrium_rocrate.py and is
vendored verbatim into every tool repo, like test_document_originators.py next to
atrium_document.py. The module it covers shipped without one, which is how 319 untested
statements reached five repos at once and dropped atrium-translator's coverage ratchet from
82.87% to 72.90% (ufal/atrium-translator run 34380233914).

The module carries its own `_selftest()`. These tests drive it and then assert the
properties its docstrings promise but the selftest does not check. Since atrium-project#71 they
also pin the agreed baseline: RO-Crate 1.2 with Process Run Crate 0.5, stable run and tool ids,
`version` for tools, the authors as each tool's `creator`, the fragment, and the CreateAction every
service returns. Conformance itself is the validator's, in the hub's CI (tools/ci/rocrate_check.py).

Since doc-schema-v2 (atrium-project#84) the record carries no run data, so a crate's runs come from
their paradata 3.0 records (or the services' actions): inputs and outputs by distribution name and
SHA-512, the record's result naming the blocks and fields written, and a root that asserts no
licence: `#no-licence-asserted` unless the caller asserts one (D2; atrium-project#6).
"""

import json
import os

import pytest

import atrium_rocrate as rc


@pytest.fixture
def record():
    return rc._sample_record()


@pytest.fixture
def crate(record):
    return rc.document_crate(record, paradata=rc._sample_paradata())


@pytest.fixture
def bare(record):
    """The record's crate with no run described."""
    return rc.document_crate(record)


def _by_id(crate):
    return {e["@id"]: e for e in crate["@graph"]}


def _refs(node):
    """Every {"@id": ...} reference anywhere under `node`."""
    if isinstance(node, dict):
        if set(node) == {"@id"}:
            yield node["@id"]
        else:
            for value in node.values():
                yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


class TestSelfTest:
    def test_selftest_passes_on_the_sample_record(self):
        """The module's own structural checks, run as a test rather than by hand."""
        import io

        stream = io.StringIO()
        assert rc._selftest(stream) == 0, stream.getvalue()


class TestDocumentCrate:
    def test_metadata_descriptor_comes_first_and_points_at_the_root(self, crate):
        first = crate["@graph"][0]
        assert first["@id"] == rc.METADATA_FILENAME
        assert first["about"] == {"@id": rc.ROOT_ID}

    def test_root_is_a_dataset_with_the_mandatory_properties(self, crate):
        root = _by_id(crate)[rc.ROOT_ID]
        assert root["@type"] == "Dataset"
        for prop in ("name", "description", "datePublished"):
            assert root.get(prop), f"root is missing {prop!r}"
        assert root["license"] == {"@id": rc.NO_LICENCE_ID}  # RO-Crate 1.2 requires one; nobody asserted one (D2)

    def test_no_reference_dangles(self, crate):
        known = set(_by_id(crate))
        for ref in sorted(set(_refs(crate["@graph"]))):
            assert ref in known or ref.startswith(("http://", "https://")), (
                f"{ref!r} is neither an entity in this crate nor an absolute URI"
            )

    def test_the_record_contributes_no_data_or_block_entities(self, crate):
        """Record schema 2.0 holds no `derived_from`, `regenerable` or stamps: the crate lists no
        files of the record and no `#block-` entities; what a run wrote is its result."""
        assert "hasPart" not in _by_id(crate)[rc.ROOT_ID]
        ids = set(_by_id(crate))
        assert not [i for i in ids if i.startswith(("#block-", "#regenerable-"))]

    def test_the_archive_managed_original_is_not_a_part(self, crate):
        """`source` is described so the crate says what it came from, but the original is
        the archive's, not the crate's, so listing it as a part would claim otherwise."""
        parts = {r["@id"] for r in _by_id(crate)[rc.ROOT_ID].get("hasPart", [])}
        assert "#source" not in parts

    def test_conforms_to_the_declared_profiles(self, crate):
        conforms = list(_refs(crate["@graph"][0].get("conformsTo", [])))
        assert conforms == [rc.ROCRATE_CONFORMS_TO]

    def test_it_is_ro_crate_1_2_with_process_run_crate_0_5_on_the_root(self, crate):
        """RO-Crate 1.2 puts the specification on the descriptor and the profiles on the root,
        each profile described as a `Profile` entity (the validator's 16.1 MUST)."""
        assert rc.ROCRATE_CONTEXT == "https://w3id.org/ro/crate/1.2/context"
        assert crate["@context"][0] == rc.ROCRATE_CONTEXT
        by_id = _by_id(crate)
        assert by_id[rc.ROOT_ID]["conformsTo"] == {"@id": "https://w3id.org/ro/wfrun/process/0.5"}
        assert "Profile" in by_id[rc.PROCESS_RUN_PROFILE]["@type"]

    def test_the_authors_are_each_tools_creator_not_the_roots_author(self, record):
        crate = rc.document_crate(record, paradata=rc._sample_paradata())
        by_id = _by_id(crate)
        assert "author" not in by_id[rc.ROOT_ID]
        tools = [e for e in crate["@graph"] if e.get("@type") == "SoftwareApplication"]
        assert tools
        for tool in tools:
            assert {c["@id"] for c in tool["creator"]} == {a["orcid"] for a in rc.authors_of(tool["alternateName"])}
            assert all(by_id[c["@id"]]["@type"] == "Person" for c in tool["creator"])

    def test_each_tool_names_its_own_authors(self):
        """Who wrote a tool is its CITATION.cff, not the union of every tool's (atrium-project#13)."""
        names = {program: [a["name"] for a in rc.authors_of(program)] for program in rc.PROGRAM_AUTHORS}
        assert names["page-classification"] == ["Kateryna Lutsai", "Dana Křivánková", "David Novák", "Pavel Straňák"]
        assert "David Spáčil" in names["ocr-postprocess"] and "David Spáčil" in names["keyword-extract"]
        assert names["translator"] == names["nlp-enrich"] == names["digital-convert"]
        assert "Dana Křivánková" not in names["translator"]
        assert rc.authors_of("translator-api") == rc.authors_of("translator")
        assert rc.authors_of("alto-postprocess") == rc.authors_of("ocr-postprocess")
        assert [a["orcid"] for a in rc.authors_of("llm-enrich")] == list(rc.CORE_AUTHORS)

    def test_a_crate_describes_only_the_people_of_its_tools(self):
        action = rc.create_action({"program": "translator-api", "tool_version": "v1.6.1-beta", "run_id": "r"})
        assert [c["name"] for c in action["instrument"]["creator"]] == ["Kateryna Lutsai", "David Novák", "Pavel Straňák"]

    def test_tools_carry_version_and_a_release_id(self, crate):
        tool = _by_id(crate)["https://github.com/ufal/atrium-ocr-postprocess/releases/tag/v1.16.0-beta"]
        assert tool["version"] == "1.16.0-beta"
        assert "softwareVersion" not in tool
        assert tool["url"] == "https://github.com/ufal/atrium-ocr-postprocess"

    @pytest.mark.parametrize(
        "version, expected",
        [
            ("v1.16.0-beta", "/releases/tag/v1.16.0-beta"),
            ("git-fbba1c3b91bc", "/tree/fbba1c3b91bc"),
            ("0.1.0.dev0+91214a1d1783", "/tree/91214a1d1783"),
            ("0.2.dev5+g1a2b3c4.d20261215", "/tree/1a2b3c4"),
            ("0.1.0.dev0", ""),
            ("1.0+local", ""),
        ],
    )
    def test_an_unreleased_build_is_identified_by_its_commit_never_by_a_release_it_does_not_have(self, version, expected):
        """aiscr-docs-pipeline#13, the cluster run of 15 December: the ATR's dev build and the hub's assemble step were
        named `.../releases/tag/v0.1.0.dev0+...` and `.../releases/tag/vgit-...`, pages that do not exist."""
        tool = rc.create_action({"program": "nlp-enrich", "run_id": "r", "tool_version": version})["instrument"]
        assert tool["@id"] == "https://github.com/ufal/atrium-nlp-enrich" + expected
        assert tool["version"] == version.lstrip("v")

    def test_a_run_without_a_recorded_version_is_identified_by_its_repository(self):
        """RO-Crate 1.2 requires a `version`: without one the tool says so instead of guessing."""
        tool = rc.create_action({"program": "nlp-enrich", "run_id": "r"})["instrument"]
        assert tool["@id"] == "https://github.com/ufal/atrium-nlp-enrich"
        assert tool["version"] == rc.UNRECORDED_VERSION

    def test_runs_are_identified_by_their_run_uuid(self, crate):
        for run_uuid in rc._SAMPLE_RUN_UUIDS.values():
            assert _by_id(crate)[run_uuid]["@type"] == "CreateAction"

    def test_a_run_without_run_uuid_keeps_its_legacy_run_id(self):
        action = rc.create_action({"program": "ocr-postprocess", "run_id": "260724-101112"})
        assert action["@id"] == "#run-ocr-postprocess-260724-101112"

    def test_action_times_are_in_the_profiles_format(self, crate):
        action = _by_id(crate)[rc._SAMPLE_RUN_UUIDS["ocr-postprocess"]]
        assert action["startTime"] == "2026-07-24T10:11:12+00:00"
        assert action["endTime"] == "2026-07-24T10:11:40+00:00"
        assert action["actionStatus"] == rc.COMPLETED_ACTION_STATUS

    def test_paradata_adds_the_image_and_the_agent(self, crate):
        by_id = _by_id(crate)
        action = by_id[rc._SAMPLE_RUN_UUIDS["ocr-postprocess"]]
        image = by_id[action["containerImage"]["@id"]]
        assert image["registry"] == "ghcr.io" and image["tag"] == "1.16.0-beta"
        assert image["additionalType"] == {"@id": rc.DOCKER_IMAGE_TYPE}
        assert by_id[action["agent"]["@id"]]["@type"] == "Organization"

    def test_the_record_result_names_the_blocks_and_fields_written(self, crate):
        """#84 §4: what a run wrote is its result's `recordFields`, not a stamp in the record."""
        by_id = _by_id(crate)
        results = [by_id[r["@id"]] for r in by_id[rc._SAMPLE_RUN_UUIDS["nlp-enrich"]]["result"]]
        record = [r for r in results if r["name"] == rc.RECORD_DISTRIBUTION]
        assert len(record) == 1 and json.loads(record[0]["recordFields"]) == {
            "entities": ["surface", "type_teitok", "type_cnec", "page", "line"]
        }
        assert {r["name"] for r in results} == {rc.RECORD_DISTRIBUTION, "atr/teitok-xml"}

    def test_one_runs_output_is_the_next_runs_input(self, crate):
        """Named by distribution and SHA-512, the record version ocr-postprocess wrote and the one
        nlp-enrich read are one entity."""
        by_id = _by_id(crate)
        wrote = {r["@id"] for r in by_id[rc._SAMPLE_RUN_UUIDS["ocr-postprocess"]]["result"]}
        read = {o["@id"] for o in by_id[rc._SAMPLE_RUN_UUIDS["nlp-enrich"]]["object"]}
        assert wrote & read

    def test_the_archive_digest_is_kept_on_the_original(self, crate):
        assert _by_id(crate)[rc.SOURCE_ID]["sha512"] == "b" * 128
        assert "sha256" not in _by_id(crate)[rc.SOURCE_ID]

    def test_a_crate_without_runs_is_complete_and_dated_by_the_epoch(self, bare):
        root = _by_id(bare)[rc.ROOT_ID]
        assert root["datePublished"] == "1970-01-01" and "mentions" not in root


class TestNoLicence:
    """D2 (atrium-project#84): no crate root names a licence the caller did not assert, and nothing
    in a crate computes one. AMČR states the document's licence on its own record crate. RO-Crate
    1.2 still requires a root `license` (rule 13.3), so without an assertion the root names
    `#no-licence-asserted`, an entity that asserts nothing (atrium-project#6, confirmed 2026-11-12)."""

    def test_a_root_without_an_assertion_names_no_licence_asserted(self, crate, record):
        frag = rc.document_crate(record, fragment=True)
        stub = rc.wrap_fragment(frag, name="stub", description="stub", date_published="2026-07-24")
        for built in (crate, rc.run_crate([record]), stub):
            by_id = _by_id(built)
            assert by_id[rc.ROOT_ID]["license"] == {"@id": rc.NO_LICENCE_ID}
            assert by_id[rc.NO_LICENCE_ID] == rc._no_licence_entity()

    def test_a_fragment_carries_no_licence_entity(self, record):
        frag = rc.document_crate(record, fragment=True)
        assert rc.NO_LICENCE_ID not in {e["@id"] for e in frag["@graph"]}  # the host's root decides

    def test_nothing_in_a_crate_computes_a_licence(self, crate):
        text = rc.to_json(crate)
        for word in ("most restrictive", "effective_license", "license_detail", "calculated"):
            assert word not in text

    def test_the_placeholder_names_no_licence_and_no_record_field(self):
        entity = rc._no_licence_entity()
        assert entity["@type"] == "CreativeWork" and entity["name"] == "No licence asserted"
        for word in ("CC BY", "provenance", "license_detail", "most restrictive", "calculated"):
            assert word not in entity["description"]

    def test_a_licence_the_caller_asserts_goes_on_the_root(self, record):
        url = "https://creativecommons.org/licenses/by-nc/4.0/"
        crate = rc.document_crate(record, license=url)
        assert _by_id(crate)[rc.ROOT_ID]["license"] == {"@id": url}
        assert url in _by_id(crate) and rc.NO_LICENCE_ID not in _by_id(crate)
        stub = rc.wrap_fragment(rc.document_crate(record, fragment=True), name="s", description="s", license=url, date_published="2026-07-24")
        assert _by_id(stub)[rc.ROOT_ID]["license"] == {"@id": url}

    def test_a_paradata_record_with_a_calculated_licence_breaks_the_contract(self):
        pd = dict(rc._sample_paradata()[0], license="CC BY-NC 4.0", license_detail={})
        assert any("licence" in p for p in rc.action_problems(rc.action_from_paradata(pd)))


class TestFragment:
    def test_a_fragment_has_no_descriptor_root_or_data_entity(self, record):
        frag = rc.document_crate(record, fragment=True)
        ids = {e["@id"] for e in frag["@graph"]}
        assert rc.METADATA_FILENAME not in ids and rc.ROOT_ID not in ids
        assert not [e for e in frag["@graph"] if e.get("@type") == "File"]

    def test_source_id_replaces_the_crates_own_original(self, record):
        frag = rc.document_crate(record, paradata=rc._sample_paradata(), fragment=True, source_id="orig")
        by_id = {e["@id"]: e for e in frag["@graph"]}
        assert rc.SOURCE_ID not in by_id
        assert rc._SAMPLE_RUN_UUIDS["nlp-enrich"] in by_id

    def test_a_wrapped_fragment_is_a_crate_whose_root_mentions_every_run(self, record):
        frag = rc.document_crate(record, paradata=rc._sample_paradata(), fragment=True)
        crate = rc.wrap_fragment(
            frag, name="stub", description="stub", license="https://x/licence", date_published="2026-07-24"
        )
        root = _by_id(crate)[rc.ROOT_ID]
        assert crate["@graph"][0]["@id"] == rc.METADATA_FILENAME
        assert set(rc._SAMPLE_RUN_UUIDS.values()) <= {m["@id"] for m in root["mentions"]}
        assert root["isBasedOn"] == {"@id": rc.SOURCE_ID}
        known = set(_by_id(crate))
        for ref in set(_refs(crate["@graph"])):
            assert ref in known or ref.startswith(("http://", "https://")), ref


class TestCreateAction:
    @pytest.fixture
    def action(self):
        return rc.create_action(
            rc._sample_paradata()[0],
            inputs=[
                rc.file_entity("atr/docproc-json", b"{}", media_type="application/json"),
                rc.record_entity("C-1", b"{}"),
            ],
            outputs=[rc.record_result({"lines": ["page", "line", "text"], "pages": ["page", "page_index"]}, b"{\n}")],
        )

    def test_the_action_meets_the_shared_contract(self, action):
        assert rc.action_problems(action) == []

    def test_its_id_is_the_runs_uuid_and_the_instrument_is_the_released_tool(self, action):
        assert action["@id"] == rc._SAMPLE_RUN_UUIDS["ocr-postprocess"]
        assert action["instrument"]["@id"].endswith("/releases/tag/v1.16.0-beta")
        assert action["instrument"]["creator"][0]["@type"] == "Person"

    def test_inputs_are_named_by_distribution_and_sha512(self, action):
        """#84 §4: never an ni:///sha-256 URI or a local path."""
        upload = action["object"][0]
        assert upload["name"] == "atr/docproc-json" and len(upload["sha512"]) == 128
        assert upload["@id"] == "#atr/docproc-json@" + upload["sha512"][:16]
        assert upload["contentSize"] == "2" and "sha256" not in upload and "stored" not in upload
        assert action["object"][1]["identifier"] == "C-1"

    def test_an_input_that_is_not_stored_is_marked_and_still_named_by_its_digest(self):
        """D23: digital-convert's docproc of a mixed document is not stored."""
        entity = rc.file_entity("atr/docproc-json", sha512="1" * 128, stored=False)
        assert entity["stored"] is False and entity["sha512"] == "1" * 128

    def test_a_file_without_a_digest_or_a_name_is_refused(self):
        with pytest.raises(ValueError):
            rc.file_entity("atr/docproc-json")
        with pytest.raises(ValueError):
            rc.file_entity("", b"{}")

    def test_the_paradata_record_travels_whole(self, action):
        assert action["paradataRecord"]["run_id"] == "260724-101112"

    def test_a_failed_run_carries_its_error(self):
        failed = rc.create_action(rc._sample_paradata()[0], status="failed", error="boom")
        assert failed["actionStatus"] == rc.FAILED_ACTION_STATUS and failed["error"] == "boom"
        with pytest.raises(ValueError):
            rc.create_action({}, status="partly")

    def test_no_agent_is_invented(self):
        record = dict(rc._sample_paradata()[0], run_agent="")
        assert "agent" not in rc.create_action(record, outputs=[rc.record_result({"pages": ["page"]}, b"{}")])

    def test_action_problems_names_what_is_missing(self, action):
        broken = dict(action, endTime="2026-07-24T10:11:40.250000+00:00", actionStatus="done")
        broken["instrument"] = dict(action["instrument"], softwareVersion="1")
        problems = " | ".join(rc.action_problems(broken))
        for word in ("endTime", "actionStatus", "softwareVersion"):
            assert word in problems

    def test_action_problems_refuses_a_1x_result(self, action):
        """A `#block-` result or an ni: id names no distribution by SHA-512; a record result must
        name its fields."""
        old = dict(action, result=[{"@id": "ni:///sha-256;x", "@type": "CreativeWork", "name": "pages"}])
        problems = " | ".join(rc.action_problems(old))
        assert "ni:" in problems and "SHA-512" in problems
        bare = dict(action["result"][0])
        bare.pop("recordFields")
        assert any("fields" in p for p in rc.action_problems(dict(action, result=[bare])))

    def test_the_action_flattens_into_a_fragment(self, action):
        frag = rc.action_fragment(action)
        by_id = {e["@id"]: e for e in frag["@graph"]}
        flat = by_id[action["@id"]]
        assert flat["instrument"] == {"@id": action["instrument"]["@id"]}
        assert isinstance(flat["paradataRecord"], str)  # a crate is flat; the record is its JSON text
        result = by_id[action["result"][0]["@id"]]
        assert json.loads(result["recordFields"]) == {"lines": ["page", "line", "text"], "pages": ["page", "page_index"]}
        assert by_id["https://orcid.org/0009-0002-4773-2797"]["@type"] == "Person"

    def test_action_from_paradata_maps_inputs_outputs_and_status(self):
        pd = rc._sample_paradata()[0]
        action = rc.action_from_paradata(pd)
        assert [o["name"] for o in action["object"]] == ["atr/docproc-json", rc.RECORD_DISTRIBUTION]
        assert action["result"][0]["recordFields"]["pages"] == ["page", "page_index", "content_status"]
        assert rc.action_problems(action) == []
        unstored = dict(pd, inputs=[{"name": "atr/docproc-json", "sha512": "2" * 128, "stored": False}])
        assert rc.action_from_paradata(unstored)["object"][0]["stored"] is False
        failed = rc.action_from_paradata(dict(pd, action_status="failed", error="ATR failed"))
        assert failed["actionStatus"] == rc.FAILED_ACTION_STATUS and failed["error"] == "ATR failed"


class TestRunCrate:
    def test_run_crate_references_document_crates_rather_than_inlining_them(self, record):
        run = rc.run_crate([record])
        ids = set(_by_id(run))
        assert rc.ROOT_ID in ids
        assert any("CTX000000001" in i for i in ids)

    def test_run_crate_stays_the_same_size_as_documents_multiply(self, record):
        """The stated design property: a run crate references per-document crates, so a
        run over five thousand documents must not produce a graph five thousand times
        larger. Growth is allowed to be linear in documents but not in their contents."""
        one = rc.run_crate([record])
        many = rc.run_crate([record] * 4)
        per_doc_growth = len(many["@graph"]) - len(one["@graph"])
        assert per_doc_growth < len(rc.document_crate(record)["@graph"])

    def test_a_failed_stage_is_a_failed_action(self, record):
        run = rc.run_crate(
            [record],
            run_paradata={"pipeline_stages": [{"order": 1, "program": "ocr-postprocess", "run_id": "r", "action_status": "failed"}]},
        )
        actions = [e for e in run["@graph"] if e.get("@type") == "CreateAction"]
        assert [a["actionStatus"] for a in actions] == [rc.FAILED_ACTION_STATUS]


class TestSourceConcepts:
    """atrium-project#51 V-5: `teater_category` holds an AMČR/TEATER label, not an ATRIUM theme, so
    the crate names the concepts in `teater_category_ids` by their own URIs and mints nothing."""

    AMCR = "https://api.aiscr.cz/id/HES-000021"
    TEATER = "https://teater.aiscr.cz/id/1333"

    @staticmethod
    def _crate(record, *items):
        return rc.document_crate(dict(record, enrichment={"items": list(items)}))

    def test_ids_become_the_sources_own_concepts(self, record):
        ids = [{"source": "amcr", "id": "HES-000021"}, {"source": "teater", "id": "1333"}]
        crate = self._crate(record, {"teater_category": "kostel", "teater_category_ids": ids})
        by_id = _by_id(crate)
        amcr = by_id[self.AMCR]
        assert (amcr["@type"], amcr["name"], amcr["termCode"]) == ("DefinedTerm", "kostel", "HES-000021")
        assert amcr["inDefinedTermSet"] == {"@id": rc.ATRIUM_BASE + "scheme/amcr-harvest"}
        assert by_id[self.TEATER]["inDefinedTermSet"] == {"@id": rc.ATRIUM_BASE + "scheme/teater-harvest"}
        assert by_id[rc.ATRIUM_BASE + "scheme/amcr-harvest"]["@type"] == "DefinedTermSet"
        assert {self.AMCR, self.TEATER} <= {r["@id"] for r in by_id[rc.ROOT_ID]["about"]}

    def test_a_label_without_ids_is_never_minted(self, record):
        crate = self._crate(record, {"teater_category": "kostel"}, {"teater_category": "hradiště", "teater_category_ids": []})
        assert "/theme/" not in rc.to_json(crate)
        assert not [e for e in crate["@graph"] if e.get("name") in ("kostel", "hradiště")]

    def test_unknown_sources_and_malformed_ids_are_skipped(self, record):
        ids = [{"source": "getty", "id": "300000000"}, {"source": "amcr", "id": ""}, "HES-000021", {"source": "amcr"}]
        crate = self._crate(record, {"teater_category": "kostel", "teater_category_ids": ids})
        assert not [e for e in crate["@graph"] if e.get("name") == "kostel"]

    def test_one_concept_under_two_labels_is_one_term_whatever_the_order(self, record):
        ref = [{"source": "amcr", "id": "HES-000021"}]
        a = {"teater_category": "zámek", "teater_category_ids": ref}
        b = {"teater_category": "hrad", "teater_category_ids": ref}
        first, second = self._crate(record, a, b), self._crate(record, b, a)
        assert rc.to_json(first) == rc.to_json(second)
        assert [e["name"] for e in first["@graph"] if e["@id"] == self.AMCR] == ["hrad"]

    def test_the_meta_text_sentinel_mints_nothing(self, record):
        """#51 acceptance: keyword-extract writes the sentinel with no ids (or none at all), and
        no concept URI is invented for it."""
        sentinel = "Nerelevantní (meta-text)"
        crate = self._crate(
            record, {"teater_category": sentinel, "teater_category_ids": []}, {"teater_category": sentinel}
        )
        assert "/theme/" not in rc.to_json(crate)
        assert not [e for e in crate["@graph"] if e.get("name") == sentinel]

    def test_two_concepts_sharing_a_label_stay_two_terms_and_are_not_made_equivalent(self, record):
        """#51 acceptance: a shared label does not make two source concepts one, and the crate
        asserts no equivalence between them."""
        other = "https://api.aiscr.cz/id/HES-000999"
        a = {"teater_category": "kostel", "teater_category_ids": [{"source": "amcr", "id": "HES-000021"}]}
        b = {"teater_category": "kostel", "teater_category_ids": [{"source": "amcr", "id": "HES-000999"}]}
        by_id = _by_id(self._crate(record, a, b))
        assert {by_id[self.AMCR]["name"], by_id[other]["name"]} == {"kostel"}
        for term in (by_id[self.AMCR], by_id[other]):
            assert not {"sameAs", "exactMatch", "closeMatch", "skos:exactMatch"} & set(term)

    def test_a_lines_further_terms_are_named_too(self, record):
        """keyword-extract#2: `additional_categories` with their parallel id lists become concepts
        as `teater_category` does; a further term without ids, or a list without its ids, adds none."""
        item = {
            "teater_category": "kostel",
            "teater_category_ids": [{"source": "amcr", "id": "HES-000021"}],
            "additional_categories": ["hradiště", "sonda"],
            "additional_category_ids": [[{"source": "teater", "id": "1333"}], []],
        }
        by_id = _by_id(self._crate(record, item))
        assert by_id[self.AMCR]["name"] == "kostel"
        assert by_id[self.TEATER]["name"] == "hradiště"
        assert not [e for e in by_id.values() if e.get("name") == "sonda"]
        unpaired = dict(item, additional_category_ids=None)
        assert self.TEATER not in _by_id(self._crate(record, unpaired))

    def test_the_source_uris_survive_degraded_mode(self, record, monkeypatch):
        monkeypatch.setattr(rc, "atrium_vocab", None)
        crate = self._crate(record, {"teater_category": "kostel", "teater_category_ids": [{"source": "amcr", "id": "HES-000021"}]})
        assert _by_id(crate)[self.AMCR]["inDefinedTermSet"] == {"@id": rc.ATRIUM_BASE + "scheme/amcr-harvest"}


class TestSerialisation:
    def test_to_json_is_byte_stable(self, crate):
        assert rc.to_json(crate) == rc.to_json(crate)

    def test_to_json_ends_with_a_newline(self, crate):
        assert rc.to_json(crate).endswith("\n")

    def test_to_json_sorts_keys_so_diffs_are_reviewable(self, crate):
        parsed = json.loads(rc.to_json(crate))
        assert list(parsed) == sorted(parsed)

    def test_write_crate_leaves_no_temporary_file(self, crate, tmp_path):
        """Write-then-rename: a crash mid-write must leave no half-written metadata that
        a consumer would read as corrupt rather than as missing."""
        path = rc.write_crate(crate, str(tmp_path))
        assert os.path.basename(path) == rc.METADATA_FILENAME
        assert [p.name for p in tmp_path.iterdir()] == [rc.METADATA_FILENAME]
        assert json.loads(open(path, encoding="utf-8").read())["@graph"]

    def test_write_crate_creates_the_directory(self, crate, tmp_path):
        out = tmp_path / "nested" / "deeper"
        rc.write_crate(crate, str(out))
        assert (out / rc.METADATA_FILENAME).is_file()


class TestCli:
    def _record_file(self, tmp_path, record):
        path = tmp_path / "CTX000000001.document.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        return str(path)

    def test_selftest_mode(self):
        assert rc._cli(["--selftest"]) == 0

    def test_document_mode_writes_a_crate(self, tmp_path, record):
        src = self._record_file(tmp_path, record)
        pd = tmp_path / "pd.json"
        pd.write_text(json.dumps(rc._sample_paradata()[0]), encoding="utf-8")
        out = tmp_path / "out"
        assert rc._cli(["--document", src, "--paradata", str(pd), "--out-dir", str(out)]) == 0
        crate = json.loads((out / rc.METADATA_FILENAME).read_text(encoding="utf-8"))
        assert rc._SAMPLE_RUN_UUIDS["ocr-postprocess"] in _by_id(crate)

    def test_document_mode_without_out_dir_writes_to_stdout(self, tmp_path, record, capsys):
        src = self._record_file(tmp_path, record)
        assert rc._cli(["--document", src]) == 0
        assert json.loads(capsys.readouterr().out)["@graph"]

    def test_fragment_mode_wraps_for_validation(self, tmp_path, record):
        src = self._record_file(tmp_path, record)
        out = tmp_path / "frag"
        assert rc._cli(["--document", src, "--fragment", "--wrap", "--out-dir", str(out)]) == 0
        crate = json.loads((out / rc.METADATA_FILENAME).read_text(encoding="utf-8"))
        assert crate["@graph"][0]["@id"] == rc.METADATA_FILENAME
        assert _by_id(crate)[rc.ROOT_ID]["license"] == {"@id": rc.NO_LICENCE_ID}

    def test_run_mode_accepts_several_records(self, tmp_path, record):
        src = self._record_file(tmp_path, record)
        out = tmp_path / "run"
        assert rc._cli(["--run", src, src, "--out-dir", str(out)]) == 0
        assert (out / rc.METADATA_FILENAME).is_file()

    def test_no_mode_is_a_usage_error(self):
        """argparse exits 2 rather than producing an empty crate."""
        with pytest.raises(SystemExit) as excinfo:
            rc._cli([])
        assert excinfo.value.code == 2


def test_every_current_program_has_its_own_repository_and_predecessors_keep_theirs():
    """Repository moves of 2026-10-01: a crate names the repository that really produced a run."""
    expect = {
        "ocr-postprocess": "atrium-ocr-postprocess",
        "keyword-extract": "atrium-keyword-extract",
        "digital-convert": "atrium-digital-convert",
        "alto-postprocess": "atrium-alto-postprocess",  # predecessors: records written before the move
        "llm-enrich": "atrium-llm-enrich",
    }
    for program, slug in expect.items():
        assert rc.REPO_URLS[program] == f"https://github.com/ufal/{slug}", program
        assert rc._repository(program + "-api", {}) == f"https://github.com/ufal/{slug}", program


# ──────────────────────────────────────────────────────────────────────────────
# The job crate and the merge (atrium-project#84 Q23)
# ──────────────────────────────────────────────────────────────────────────────

_RECORD = rc.RECORD_DISTRIBUTION


def _sha(char):
    return char * 128


def _entry(name, char, stored=True, fields=None):
    entry = {"name": name, "sha512": _sha(char), "stored": stored}
    if fields is not None:
        entry["record_fields"] = fields
    return entry


def _run(program, n, inputs, outputs, *, minute=0, config=None, status="completed"):
    """A paradata 3.0 record of one run of `program`, started at 10:<minute>."""
    return {
        "schema_version": "3.0",
        "program": program,
        "tool_version": "1.0.0",
        "docker_image": "ghcr.io/ufal/atrium-{}-api:1.0.0".format(program.replace("-api", "")),
        "python_version": "3.11.15",
        "run_id": "261209-10{:02d}00".format(minute),
        "run_uuid": "urn:uuid:00000000-0000-4000-8000-{:012d}".format(n),
        "action_status": status,
        "error": "it broke" if status == "failed" else None,
        "start_time": "2026-12-09T10:{:02d}:00+00:00".format(minute),
        "end_time": "2026-12-09T10:{:02d}:30+00:00".format(minute),
        "config": config if config is not None else {"script": program},
        "inputs": inputs,
        "outputs": outputs,
        "components": [],
        "limits": [],
    }


@pytest.fixture
def chain():
    """digital-convert (docproc, stored) -> ocr-postprocess (record v1) -> page-classification (v2)
    -> nlp-enrich (v3 and TEITOK) -> keyword-extract (v4), each with a command line's file beside."""
    return [
        _run("digital-convert", 1, [_entry("original", "0")], [_entry("atr/docproc-json", "1")], minute=1),
        _run("ocr-postprocess", 2, [_entry("atr/docproc-json", "1")], [_entry(_RECORD, "2", fields={"lines": ["text"]})], minute=2),
        _run(
            "page-classification",
            3,
            [_entry(_RECORD, "2"), _entry("C-1-1.png", "a", stored=False)],
            [_entry(_RECORD, "3", fields={"pages": ["category"]}), _entry("top3.csv", "b", stored=False)],
            minute=3,
        ),
        _run("nlp-enrich", 4, [_entry(_RECORD, "3")], [_entry(_RECORD, "4", fields={"entities": ["surface"]}), _entry("atr/teitok-xml", "5")], minute=4),
        _run("keyword-extract", 5, [_entry(_RECORD, "4")], [_entry(_RECORD, "6", fields={"keywords": ["term"]})], minute=5),
    ]


def _mentions(crate):
    return [m["@id"] for m in _by_id(crate)[rc.ROOT_ID].get("mentions", [])]


def _uuid(n):
    return "urn:uuid:00000000-0000-4000-8000-{:012d}".format(n)


class TestJobCrate:
    def test_a_new_job_crate_is_a_crate_with_no_run(self):
        job = rc.job_crate("C-1")
        root = _by_id(job)[rc.ROOT_ID]
        assert job["@graph"][0]["@id"] == rc.METADATA_FILENAME and "mentions" not in root
        assert root["identifier"] == {"@id": "#doc_id"} and rc.doc_id_of(job) == "C-1"
        assert root["license"] == {"@id": rc.NO_LICENCE_ID} and rc.verify_job_crate(job) == []

    def test_a_service_adds_to_its_own_block_and_to_no_other(self, chain):
        job = rc.put_block(rc.job_crate("C-1"), "ocr-postprocess", [chain[1]])
        assert list(rc.blocks_of(job)) == ["ocr-postprocess"]
        with pytest.raises(rc.JobConflict, match="cannot go into the block"):
            rc.put_block(job, "ocr-postprocess", [chain[2]])
        after = rc.put_block(job, "page-classification", [rc.action_from_paradata(chain[2])])
        assert rc.check_update(job, after, "page-classification") == []
        assert rc.blocks_of(after)["ocr-postprocess"] == rc.blocks_of(job)["ocr-postprocess"]

    def test_a_service_and_its_command_line_share_a_block(self, chain):
        service_run = dict(chain[2], program="page-classification-api")
        assert rc.service_of(service_run) == rc.service_of(chain[2]) == "page-classification"

    def test_the_file_is_a_function_of_its_blocks(self, chain):
        job = rc.job_crate("C-1")
        for run in chain:
            job = rc.put_block(job, rc.service_of(run), [run])
        again = rc.job_crate("C-1")
        for run in reversed(chain):
            again = rc.put_block(again, rc.service_of(run), [rc.action_from_paradata(run)])
        assert rc.to_json(job) == rc.to_json(again)
        assert _mentions(job) == [_uuid(n) for n in range(1, 6)]  # oldest first

    def test_an_edit_outside_put_block_is_found(self, chain):
        job = rc.put_block(rc.job_crate("C-1"), "ocr-postprocess", [chain[1]])
        edited = json.loads(rc.to_json(job))
        _by_id(edited)[_uuid(2)]["endTime"] = "2026-12-09T23:00:00+00:00"
        assert any("not the rendering" in p for p in rc.verify_job_crate(edited))
        assert rc.verify_job_crate({"name": "x"}) == ["not an RO-Crate: no @graph"]

    def test_check_update_names_a_changed_block_and_a_changed_document(self, chain):
        job = rc.put_block(rc.job_crate("C-1"), "ocr-postprocess", [chain[1]])
        other = rc.put_block(job, "nlp-enrich", [chain[3]])
        assert any("block of 'nlp-enrich' changed" in p for p in rc.check_update(job, other, "ocr-postprocess"))
        moved = rc.job_crate("C-2", rc.blocks_of(job))
        assert any("document id changed" in p for p in rc.check_update(job, moved, "ocr-postprocess"))

    def test_a_pipeline_run_takes_the_place_of_its_stages_in_any_order(self, chain):
        stage_a = _run("nlp-enrich", 11, [_entry(_RECORD, "3")], [_entry("C-1.conllu", "c", stored=False)], minute=4, config={"script": "a"})
        stage_b = _run("nlp-enrich", 12, [_entry("C-1.conllu", "c", stored=False)], [_entry(_RECORD, "4", fields={"entities": ["surface"]})], minute=5, config={"script": "b"})
        merged = dict(
            _run("nlp-enrich", 13, [], [], minute=4),
            record_type=rc.PIPELINE_RUN,
            pipeline="nlp-enrich",
            pipeline_stages=[dict(stage_a, order=1), dict(stage_b, order=2)],
        )
        merged.pop("program")
        merged.pop("inputs")
        merged.pop("outputs")
        orders = ([stage_a, stage_b, merged], [merged, stage_b, stage_a], [stage_a, merged, stage_b])
        crates = []
        for order in orders:
            job = rc.job_crate("C-1")
            for run in order:
                job = rc.put_block(job, "nlp-enrich", [run])
            crates.append(rc.to_json(job))
        assert len(set(crates)) == 1
        (record,) = rc.blocks_of(json.loads(crates[0]))["nlp-enrich"]
        # Its own inputs and outputs, from its stages (atrium_paradata.pipeline_io): the CoNLL-U was internal.
        assert [(e["name"], e["sha512"][0]) for e in record["inputs"]] == [(_RECORD, "3")]
        assert [(e["name"], e["sha512"][0]) for e in record["outputs"]] == [(_RECORD, "4")]

    @pytest.mark.parametrize("policy,kept", [("replace", 21), ("keep", 2)])
    def test_a_rerun_of_a_step_on_the_same_inputs_follows_the_policy(self, chain, policy, kept):
        rerun = dict(chain[1], run_uuid=_uuid(21), start_time="2026-12-09T11:00:00+00:00", end_time="2026-12-09T11:00:30+00:00")
        for order in ([chain[1], rerun], [rerun, chain[1]]):
            job = rc.job_crate("C-1")
            for run in order:
                job = rc.put_block(job, "ocr-postprocess", [run], on_rerun=policy)
            assert [r["run_uuid"] for r in rc.blocks_of(job)["ocr-postprocess"]] == [_uuid(kept)]

    def test_the_later_of_two_runs_in_one_second_is_told_by_its_microseconds(self, chain):
        early = dict(chain[1], run_uuid=_uuid(99), end_time="2026-12-09T10:02:30.100000+00:00")
        late = dict(chain[1], run_uuid=_uuid(21), end_time="2026-12-09T10:02:30.900000+00:00")
        for order in ([early, late], [late, early]):
            job = rc.job_crate("C-1")
            for run in order:
                job = rc.put_block(job, "ocr-postprocess", [run])
            assert [r["run_uuid"] for r in rc.blocks_of(job)["ocr-postprocess"]] == [_uuid(21)]

    def test_a_rerun_under_fail_is_refused_and_the_policy_comes_from_the_environment(self, chain, monkeypatch):
        job = rc.put_block(rc.job_crate("C-1"), "ocr-postprocess", [chain[1]])
        monkeypatch.setenv(rc.ENV_JOB_ON_RERUN, "fail")
        with pytest.raises(rc.JobRerun):
            rc.put_block(job, "ocr-postprocess", [dict(chain[1], run_uuid=_uuid(21))])
        # Other inputs are no re-run.
        other = dict(chain[1], run_uuid=_uuid(22), inputs=[dict(chain[1]["inputs"][0], sha512="7" * 128)])
        assert len(rc.blocks_of(rc.put_block(job, "ocr-postprocess", [other]))["ocr-postprocess"]) == 2

    def test_a_command_line_and_a_service_call_on_the_same_inputs_are_one_step(self, chain):
        """The step is the record type and the inputs, not the settings or the interface: a command line records
        `command`, a service call `endpoint`, and either replaces the other."""
        cli = dict(chain[1], config={"command": "build_record", "score": True})
        call = dict(chain[1], run_uuid=_uuid(21), config={"endpoint": "/build_record", "score": False}, end_time="2026-12-09T11:00:30+00:00")
        job = rc.put_block(rc.put_block(rc.job_crate("C-1"), "ocr-postprocess", [cli]), "ocr-postprocess", [call])
        assert [r["run_uuid"] for r in rc.blocks_of(job)["ocr-postprocess"]] == [_uuid(21)]

    def test_one_run_twice_is_added_once_and_one_id_with_two_contents_is_refused(self, chain):
        job = rc.put_block(rc.job_crate("C-1"), "ocr-postprocess", [chain[1], chain[1]])
        assert len(rc.blocks_of(job)["ocr-postprocess"]) == 1
        with pytest.raises(rc.JobConflict, match="different contents"):
            rc.put_block(job, "ocr-postprocess", [dict(chain[1], tool_version="9.9.9")])
        with pytest.raises(rc.JobConflict, match="already in the block"):
            rc.put_block(job, "nlp-enrich", [dict(chain[3], run_uuid=_uuid(2))])

    def test_an_action_its_record_does_not_describe_or_a_run_without_its_id_is_refused(self, chain):
        action = rc.action_from_paradata(chain[1])
        with pytest.raises(rc.JobConflict, match="not the one its paradata record describes"):
            rc.put_block(rc.job_crate(), "ocr-postprocess", [dict(action, name="renamed")])
        with pytest.raises(rc.JobConflict, match="run_uuid"):
            rc.put_block(rc.job_crate(), "ocr-postprocess", [dict(chain[1], run_uuid="")])

    def test_the_job_crate_feeds_the_document_crate(self, chain, record):
        job = rc.job_crate("C-1")
        for run in chain:
            job = rc.put_block(job, rc.service_of(run), [run])
        crate = rc.document_crate(record, job=job)
        assert {_uuid(n) for n in range(1, 6)} <= set(_mentions(crate))
        assert len(rc.job_actions(job)) == 5 and all(not rc.action_problems(a) for a in rc.job_actions(job))

    def test_a_file_is_created_locked_and_written_whole(self, chain, tmp_path):
        path = tmp_path / "jobs" / "C-1.job.json"
        rc.add_to_job_file(str(path), [chain[1]], doc_id="C-1")
        rc.add_to_job_file(str(path), [rc.action_from_paradata(chain[2])])
        job = json.loads(path.read_text(encoding="utf-8"))
        assert rc.doc_id_of(job) == "C-1" and sorted(rc.blocks_of(job)) == ["ocr-postprocess", "page-classification"]
        assert sorted(p.name for p in path.parent.iterdir()) == [".C-1.job.json.lock", "C-1.job.json"]
        path.write_text(path.read_text(encoding="utf-8").replace("ATRIUM job crate", "A job crate"), encoding="utf-8")
        with pytest.raises(rc.JobConflict, match="not a job crate"):
            rc.add_to_job_file(str(path), [chain[3]])

    def test_a_command_line_run_joins_the_job_crate_the_environment_names(self, tmp_path, monkeypatch):
        import atrium_paradata

        job = tmp_path / "C-1.job.json"
        monkeypatch.setenv("ATRIUM_PARADATA_JOB", str(job))
        logger = atrium_paradata.ParadataLogger("ocr-postprocess", {"script": "build_record"}, paradata_dir=str(tmp_path / "pd"), version="1.0.0")
        logger.add_input("atr/docproc-json", b"{}")
        logger.add_output(_RECORD, b"{}", record_fields={"lines": ["text"]})
        logger.finalize()
        (record,) = rc.blocks_of(json.loads(job.read_text(encoding="utf-8")))["ocr-postprocess"]
        assert record == json.loads(json.dumps(logger.record))
        # A run that cannot join fails the step.
        monkeypatch.setenv("ATRIUM_PARADATA_JOB_ON_RERUN", "fail")
        again = atrium_paradata.ParadataLogger("ocr-postprocess", {"script": "build_record"}, paradata_dir=str(tmp_path / "pd"), version="1.0.0")
        again.add_input("atr/docproc-json", b"{}")
        with pytest.raises(RuntimeError, match="cannot join the job crate"):
            again.finalize()

    def test_a_service_call_joins_only_the_job_crate_it_is_given(self, tmp_path, monkeypatch):
        """A run that writes no paradata file is a service call: stateless, it never reads the variable, so
        a service started with it set cannot gather every request's run into one file."""
        import atrium_paradata

        shared = tmp_path / "shared.job.json"
        monkeypatch.setenv("ATRIUM_PARADATA_JOB", str(shared))
        call = atrium_paradata.ParadataLogger("ocr-postprocess", {"script": "build_record"}, paradata_dir=None, version="1.0.0")
        call.add_input("atr/docproc-json", b"{}")
        assert call.finalize() == "" and not shared.exists()
        given = tmp_path / "given.job.json"
        call = atrium_paradata.ParadataLogger("ocr-postprocess", {"script": "build_record"}, paradata_dir=None, version="1.0.0", job_crate=str(given))
        call.add_input("atr/docproc-json", b"{}")
        call.finalize()
        assert list(rc.blocks_of(json.loads(given.read_text(encoding="utf-8")))) == ["ocr-postprocess"]
        assert not shared.exists()

    def test_a_merged_pipeline_run_names_its_own_inputs_and_outputs_and_replaces_its_stages(self, tmp_path, monkeypatch):
        import atrium_paradata

        job = tmp_path / "C-1.job.json"
        monkeypatch.setenv("ATRIUM_PARADATA_JOB", str(job))
        paths = []
        for script, read, wrote in (("one", ("in.txt", b"a"), ("mid.tsv", b"b")), ("two", ("mid.tsv", b"b"), ("out.tsv", b"c"))):
            logger = atrium_paradata.ParadataLogger("nlp-enrich", {"script": script}, paradata_dir=str(tmp_path / "pd"), version="1.0.0")
            logger.add_input(read[0], read[1], stored=False)
            logger.add_output(wrote[0], wrote[1], stored=False)
            paths.append(logger.finalize())
        assert len(rc.blocks_of(json.loads(job.read_text(encoding="utf-8")))["nlp-enrich"]) == 2
        out = atrium_paradata.merge_run_paradata(paths, str(tmp_path / "pd" / "run_pipeline-run.json"), pipeline="nlp-enrich")
        merged = json.loads(open(out, encoding="utf-8").read())
        assert [e["name"] for e in merged["inputs"]] == ["in.txt"] and [e["name"] for e in merged["outputs"]] == ["out.tsv"]
        (record,) = rc.blocks_of(json.loads(job.read_text(encoding="utf-8")))["nlp-enrich"]
        assert record["run_uuid"] == merged["run_uuid"]

    def test_pipeline_io_joins_the_record_fields_and_keeps_the_last_version(self):
        import atrium_paradata

        stages = [
            {"order": 1, "inputs": [_entry(_RECORD, "1")], "outputs": [_entry(_RECORD, "2", fields={"pages": ["a"]}), _entry("x.tsv", "7", False)]},
            {"order": 2, "inputs": [_entry(_RECORD, "2"), _entry("x.tsv", "7", False)], "outputs": [_entry(_RECORD, "3", fields={"pages": ["b"], "lines": ["c"]})]},
        ]
        inputs, outputs = atrium_paradata.pipeline_io(stages)
        assert inputs == [_entry(_RECORD, "1")]
        assert outputs == [_entry(_RECORD, "3", fields={"pages": ["a", "b"], "lines": ["c"]})]


class TestMerge:
    def _merge(self, runs, **options):
        return rc.merge_job(runs, doc_id="C-1", **options)

    def test_each_distribution_gets_its_chain_in_order(self, chain):
        result = self._merge(chain)
        assert sorted(result["paradata"]) == ["atr/docproc-json", "atr/teitok-xml", _RECORD]
        record = result["paradata"][_RECORD]
        assert _mentions(record) == [_uuid(n) for n in (2, 3, 4, 5)]
        assert _by_id(record)[rc.ROOT_ID]["about"] == {"@id": "#{}@{}".format(_RECORD, _sha("6")[:16])}
        assert _mentions(result["paradata"]["atr/teitok-xml"]) == [_uuid(4)]
        assert _mentions(result["paradata"]["atr/docproc-json"]) == [_uuid(1)]  # stored: its own paradata

    def test_merging_gives_the_bytes_of_accumulating_whatever_the_order(self, chain):
        job = rc.job_crate("C-1")
        for run in chain:
            job = rc.put_block(job, rc.service_of(run), [run])
        assert rc.to_json(self._merge(list(reversed(chain)))["job"]) == rc.to_json(job)
        mixed = self._merge([rc.put_block(rc.job_crate("C-1"), "ocr-postprocess", [chain[1]])] + chain[:1] + [rc.action_from_paradata(r) for r in chain[2:]])
        assert rc.to_json(mixed["job"]) == rc.to_json(job)
        assert {k: rc.to_json(v) for k, v in mixed["paradata"].items()} == {k: rc.to_json(v) for k, v in self._merge(chain)["paradata"].items()}

    def test_a_distributions_paradata_name_distributions_only_unless_all_is_asked(self, chain):
        record = self._merge(chain)["paradata"][_RECORD]
        names = {e.get("name") for e in record["@graph"] if e.get("sha512")}
        assert "C-1-1.png" not in names and "top3.csv" not in names
        assert "C-1-1.png" not in rc.to_json(record)  # nor in the paradata record it carries
        everything = self._merge(chain, projection="all")["paradata"][_RECORD]
        assert "C-1-1.png" in {e.get("name") for e in everything["@graph"]}
        assert "C-1-1.png" in rc.to_json(self._merge(chain)["job"])  # the job crate keeps every file

    def test_an_unstored_output_belongs_where_it_is_read(self, chain):
        chain[0]["outputs"] = [_entry("atr/docproc-json", "1", stored=False)]
        result = self._merge(chain)
        assert "atr/docproc-json" not in result["paradata"]
        assert _mentions(result["paradata"][_RECORD]) == [_uuid(n) for n in (1, 2, 3, 4, 5)]

    def test_store_names_what_is_stored(self, chain):
        result = self._merge(chain, stored={_RECORD: _sha("6")})
        assert sorted(result["paradata"]) == [_RECORD]
        assert _mentions(result["paradata"][_RECORD])[0] == _uuid(1)  # the docproc is not stored, so it joins

    def test_a_step_feeding_nothing_stored_stays_in_the_job_crate(self, chain):
        side = _run("translator", 6, [_entry("metadata", "8")], [_entry("metadata-en", "9", stored=False)], minute=6)
        result = self._merge(chain + [side])
        assert "metadata-en" not in result["paradata"] and _uuid(6) in _mentions(result["job"])
        assert all(_uuid(6) not in _mentions(c) for c in result["paradata"].values())

    def test_an_unchanged_write_is_no_write(self, chain):
        echo = _run("keyword-extract", 7, [_entry(_RECORD, "6")], [_entry(_RECORD, "6", fields={"keywords": []})], minute=7, config={"script": "again"})
        assert _mentions(self._merge(chain + [echo])["paradata"][_RECORD]) == [_uuid(n) for n in (2, 3, 4, 5)]

    def test_every_problem_is_listed_at_once(self, chain):
        fork = _run("translator", 8, [_entry(_RECORD, "3")], [_entry(_RECORD, "7", fields={"x": ["y"]})], minute=8)
        twice = _run("nlp-enrich", 9, [_entry(_RECORD, "2")], [_entry(_RECORD, "4", fields={"entities": ["surface"]})], minute=9)
        batch = _run("keyword-extract", 10, [_entry(_RECORD, "4"), _entry(_RECORD, "3")], [_entry(_RECORD, "a", fields={"k": ["v"]})], minute=10, config={"script": "batch"})
        failed = _run("page-classification", 14, [_entry(_RECORD, "6")], [], minute=11, status="failed", config={"script": "p"})
        with pytest.raises(rc.MergeError) as exc:
            self._merge(chain + [fork, twice, batch, failed], expect=["translator", "digital-convert", "galaxy"])
        text = "\n".join(exc.value.problems)
        for expected in ("forks", "written twice", "read 2 versions", "the run failed", "no run of galaxy"):
            assert expected in text, expected
        assert "no run of translator" not in text

    def test_a_stored_version_must_end_a_chain_a_step_wrote(self, chain):
        for stored, expected in (({_RECORD: _sha("f")}, "written by no step"), ({_RECORD: _sha("4")}, "not the end of its chain")):
            with pytest.raises(rc.MergeError, match=expected):
                self._merge(chain, stored=stored)

    def test_two_current_versions_are_a_broken_chain(self, chain):
        stray = _run("ocr-postprocess", 15, [_entry("atr/docproc-json", "e")], [_entry(_RECORD, "d", fields={"lines": ["text"]})], minute=12, config={"script": "other"})
        with pytest.raises(rc.MergeError, match="broken chain"):
            self._merge(chain + [stray])

    def test_an_unstored_docproc_beside_the_stored_one_is_no_second_version(self, chain):
        """The November route (chain run of 2026-12-16, R4): digital-convert's docproc, not stored, keeps its
        name beside the ATR's stored one, and ocr-postprocess reads both. Without --store the draft check
        took it for a second current version; two stored ends still are one."""
        chain[0]["outputs"] = [_entry("atr/docproc-json", "1", stored=False)]
        atr = _run("atr", 16, [_entry("original", "0")], [_entry("atr/docproc-json", "7")], minute=1)
        atr["repository"] = "https://github.com/ARUP-CAS/aiscr-atr"
        chain[1]["inputs"] = [_entry("atr/docproc-json", "7"), _entry("atr/docproc-json", "1", stored=False)]
        result = self._merge(chain + [atr])
        assert _mentions(result["paradata"]["atr/docproc-json"]) == [_uuid(16)]
        assert _uuid(1) in _mentions(result["paradata"][_RECORD])
        chain[0]["outputs"] = [_entry("atr/docproc-json", "1")]
        with pytest.raises(rc.MergeError, match="broken chain"):
            self._merge(chain + [atr])

    def test_an_incomplete_action_and_two_documents_are_problems(self, chain):
        chain[1]["tool_version"] = ""
        job = rc.job_crate("C-2")
        with pytest.raises(rc.MergeError) as exc:
            self._merge(chain + [job])
        text = "\n".join(exc.value.problems)
        assert "version is not recorded" in text and "different documents" in text

    def test_the_full_check_applies_the_merge_rules(self, chain):
        job = rc.job_crate("C-1")
        for run in chain:
            job = rc.put_block(job, rc.service_of(run), [run])
        assert rc.verify_job_crate(job, full=True) == []
        assert rc.verify_job_crate(job, full=True, expect=["translator"]) == ["no run of translator (expected)"]

    def test_the_original_keeps_the_name_the_workflow_passed(self, chain):
        """atrium-project#84, 13 December: the original's distribution name is whatever the workflow
        passes in, and no tool renames it."""
        chain[0]["inputs"] = [_entry("soubor", "0")]
        docproc = self._merge(chain, original_name="soubor")["paradata"]["atr/docproc-json"]
        assert "#soubor@" + _sha("0")[:16] in _by_id(docproc)
        default = self._merge(chain)["paradata"]["atr/docproc-json"]
        assert "#soubor@" + _sha("0")[:16] not in _by_id(default)

    def test_a_step_that_renamed_the_original_fails_the_merge(self, chain):
        with pytest.raises(rc.MergeError, match="names the original 'original', not 'soubor'"):
            self._merge(chain, original_name="soubor")
        for wrong in ("atrium/document-json", "a b", "", "https://x"):
            with pytest.raises(ValueError):
                rc.distribution_names(wrong)

    def test_an_assembled_docproc_names_digital_convert_the_atr_and_the_assembling_step(self):
        """docproc 1.1 (ARUP-CAS/aiscr-docs-pipeline#22, #13): digital-convert's docproc and the ATR's
        docproc of the forced pages are not stored; the pipeline assembles them into the stored
        `atr/docproc-json`, whose paradata keep both histories."""
        runs = [
            _run("digital-convert", 1, [_entry("original", "0")], [_entry("atr/docproc-json", "1", stored=False)], minute=1),
            _run("atr", 2, [_entry("original", "0")], [_entry("docproc-atr", "a", stored=False)], minute=2),
            _run("docproc-assemble", 3, [_entry("atr/docproc-json", "1", stored=False), _entry("docproc-atr", "a", stored=False)],
                 [_entry("atr/docproc-json", "b")], minute=3),
            _run("ocr-postprocess", 4, [_entry("atr/docproc-json", "b")], [_entry(_RECORD, "c", fields={"lines": ["text"]})], minute=4),
        ]
        # Steps no ÚFAL table knows record their repository themselves (the instrument needs a URL).
        runs[1]["repository"] = "https://github.com/ARUP-CAS/aiscr-atr"
        runs[2]["repository"] = "https://github.com/ufal/atrium-project"
        # Their builds are unreleased: each names the commit that ran (#13), never a release page.
        runs[1]["tool_version"] = "0.1.0.dev0+91214a1d1783"
        runs[2]["tool_version"] = "git-fbba1c3b91bc"
        result = self._merge(runs, stored={"atr/docproc-json": _sha("b"), _RECORD: _sha("c")})
        assert sorted(result["paradata"]) == ["atr/docproc-json", _RECORD]
        docproc = result["paradata"]["atr/docproc-json"]
        assert _mentions(docproc) == [_uuid(n) for n in (1, 2, 3)]
        graph = _by_id(docproc)
        assert "https://github.com/ARUP-CAS/aiscr-atr/tree/91214a1d1783" in graph
        assert "https://github.com/ufal/atrium-project/tree/fbba1c3b91bc" in graph
        assert not [i for i in graph if "/releases/tag/vgit-" in i or "/releases/tag/v0.1.0.dev0" in i]
        for name, char in (("atr/docproc-json", "1"), ("docproc-atr", "a")):
            assert graph["#{}@{}".format(name, _sha(char)[:16])].get("stored") is False
        assert _mentions(result["paradata"][_RECORD]) == [_uuid(4)]

    def test_the_two_lists_of_distribution_names_agree(self):
        import atrium_paradata as ap

        assert rc.distribution_names() == rc.AMCR_DISTRIBUTIONS
        assert set(ap.OTHER_DISTRIBUTIONS) == set(rc.AMCR_DISTRIBUTIONS) - {ap.ORIGINAL_DISTRIBUTION}
        assert ap.ORIGINAL_DISTRIBUTION == rc.ORIGINAL_NAME
        assert ap.original_distribution(None) == ap.original_distribution("") == "original"
        assert ap.original_distribution("soubor/pdf") == "soubor/pdf"
        for wrong in ("metadata", "a\tb", "x" * 129, "s3://x", 7):
            with pytest.raises(ValueError):
                ap.original_distribution(wrong)

    def test_write_job_writes_the_views_asked_for(self, chain, tmp_path):
        result = self._merge(chain)
        paths = rc.write_job(result, str(tmp_path))
        assert sorted(os.path.relpath(p, tmp_path) for p in paths) == sorted(
            os.path.join(*parts, rc.METADATA_FILENAME)
            for parts in (["job"], ["paradata", "atr", "docproc-json"], ["paradata", "atr", "teitok-xml"], ["paradata", "atrium", "document-json"])
        )
        assert rc.write_job(result, str(tmp_path / "only"), views=["paradata"])[0].startswith(str(tmp_path / "only" / "paradata"))


def _atr_crate(output, *, limits=None, source_sha="0"):
    """The open ATR's `--paradata` crate (ARUP-CAS/aiscr-atr at 91214a1, `atr/paradata.py`) for `output`."""
    summary = {"pages": 2, "routes": {"forced": 1, "digital": 1}, "forced_pages": {"2": "no_text_layer"}, "recognized_blocks": 3}
    if limits:
        summary["limits_applied"] = limits
    import hashlib

    return {
        "@context": ["https://w3id.org/ro/crate/1.1/context", {"wfrun": "https://w3id.org/ro/terms/workflow-run#"}],
        "@graph": [
            {
                "@id": "#atr-run",
                "@type": "CreateAction",
                "name": "ATR: document layout and text",
                "agent": {"@id": "#atr-service", "@type": "SoftwareApplication", "name": "aiscr-atr", "softwareVersion": "0.1.0.dev0"},
                "instrument": [
                    {"@id": "#component-00-renderer", "@type": "SoftwareApplication", "name": "pypdfium2", "softwareVersion": "5.0.0", "additionalType": "renderer", "license": "Apache-2.0 OR BSD-3-Clause"},
                    {"@id": "#component-01-recognizer", "@type": "SoftwareApplication", "name": "PaddlePaddle/PaddleOCR-VL-1.6", "softwareVersion": "132c45f", "additionalType": "recognizer", "license": "Apache-2.0"},
                ],
                "object": [{"@id": "#source", "@type": "File", "name": "report.pdf", "sha512": _sha(source_sha), "encodingFormat": "application/pdf"}],
                "result": [{"@id": "#result", "@type": "File", "additionalType": "atr/docproc-json", "encodingFormat": "application/json", "contentSize": len(output), "sha512": hashlib.sha512(output).hexdigest()}],
                "actionStatus": "CompletedActionStatus",
                "startTime": "2026-12-15T11:42:07.123456+00:00",
                "endTime": "2026-12-15T11:44:12.654321+00:00",
                "wfrun:summary": summary,
            }
        ],
    }


class TestAtrRun:
    """The open ATR's run joins the job crate (aiscr-docs-pipeline#13): its own crate becomes a paradata record."""

    OUTPUT = b'{"version":"1.1","pageCount":2}'

    def test_a_mixed_documents_atr_output_is_docproc_atr_not_stored(self):
        import atrium_paradata as ap

        record = ap.atr_run_record(_atr_crate(self.OUTPUT), self.OUTPUT, stored=False, original_name="soubor")
        assert (record["program"], record["tool_version"], record["repository"]) == ("atr", "0.1.0.dev0", ap.ATR_REPOSITORY)
        assert record["run_id"] == "261215-114207" and record["run_uuid"].startswith("urn:uuid:")
        assert record["inputs"] == [{"name": "soubor", "sha512": _sha("0"), "media_type": "application/pdf", "stored": True}]
        assert [(o["name"], o["stored"]) for o in record["outputs"]] == [(ap.ATR_DOCPROC_DISTRIBUTION, False)]
        component = record["components"][1]
        assert (component["name"], component["version"], component["license"]) == ("PaddlePaddle/PaddleOCR-VL-1.6", "132c45f", "Apache-2.0")
        assert "license_basis" not in component, "each component's own terms, nothing calculated (D2)"
        assert record["parameters"]["forced_pages"] == {"2": "no_text_layer"}
        assert record["action_status"] == "completed" and record["limits"] == []
        again = ap.atr_run_record(_atr_crate(self.OUTPUT), self.OUTPUT, stored=False, original_name="soubor")
        assert again["run_uuid"] == record["run_uuid"], "the same run is one run"

    def test_a_scanned_documents_atr_output_is_the_stored_docproc(self):
        import atrium_paradata as ap

        record = ap.atr_run_record(_atr_crate(self.OUTPUT), self.OUTPUT, stored=True)
        assert [(o["name"], o["stored"]) for o in record["outputs"]] == [("atr/docproc-json", True)]
        assert record["inputs"][0]["name"] == "original"

    def test_a_lower_render_dpi_is_sampled_and_an_unknown_limit_is_refused(self):
        import atrium_paradata as ap

        crate = _atr_crate(self.OUTPUT, limits=[{"limit": "max_page_pixels", "value": 40000000, "pages": [3, 7]}])
        (note,) = ap.atr_run_record(crate, self.OUTPUT, stored=True)["limits"]
        assert (note["limit"], note["effect"], note["count"], note["detail"]) == ("max_page_pixels", "sampled", 2, "pages 3, 7")
        with pytest.raises(ValueError, match="unknown"):
            ap.atr_run_record(_atr_crate(self.OUTPUT, limits=[{"limit": "max_blocks"}]), self.OUTPUT, stored=True)

    def test_other_bytes_or_an_unknown_or_other_original_are_refused(self):
        import atrium_paradata as ap

        with pytest.raises(ValueError, match="other bytes"):
            ap.atr_run_record(_atr_crate(self.OUTPUT), self.OUTPUT + b" ", stored=True)
        with pytest.raises(ValueError, match="another original"):
            ap.atr_run_record(_atr_crate(self.OUTPUT), self.OUTPUT, stored=True, original_sha512=_sha("9"))
        crate = _atr_crate(self.OUTPUT)
        del crate["@graph"][0]["object"][0]["sha512"]  # the ATR's command line names none
        with pytest.raises(ValueError, match="unknown"):
            ap.atr_run_record(crate, self.OUTPUT, stored=True)
        record = ap.atr_run_record(crate, self.OUTPUT, stored=True, original_sha512=_sha("0"))
        assert record["inputs"][0]["sha512"] == _sha("0")

    def test_the_cli_adds_it_and_the_merge_names_the_atr_with_its_components(self, tmp_path, capsys):
        job, crate, out = tmp_path / "job.json", tmp_path / "atr.paradata.json", tmp_path / "atr.docproc.json"
        crate.write_text(json.dumps(_atr_crate(self.OUTPUT)), encoding="utf-8")
        out.write_bytes(self.OUTPUT)
        assert rc._cli(["--job", str(job), "--job-init", "--doc-id", "C-1"]) == 0
        with pytest.raises(SystemExit):
            rc._cli(["--job", str(job), "--job-add-atr", str(crate)])  # its output is needed
        assert rc._cli(["--job", str(job), "--job-add-atr", str(crate), "--atr-output", str(out), "--atr-stored"]) == 0
        out.write_bytes(self.OUTPUT + b"\n")
        capsys.readouterr()
        assert rc._cli(["--job", str(job), "--job-add-atr", str(crate), "--atr-output", str(out)]) == 1
        assert "other bytes" in capsys.readouterr().err
        import hashlib

        stored = {"atr/docproc-json": hashlib.sha512(self.OUTPUT).hexdigest()}
        result = rc.merge_job([json.loads(job.read_text(encoding="utf-8"))], doc_id="C-1", stored=stored)
        graph = _by_id(result["paradata"]["atr/docproc-json"])
        assert graph["https://github.com/ARUP-CAS/aiscr-atr"]["version"] == "0.1.0.dev0", "a dev build: its repository"
        (run,) = [e for e in graph.values() if e.get("@type") == "CreateAction"]
        assert run["name"] == "aiscr-atr run 261215-114207", "named and dated, not unidentified"


class TestJobCli:
    def _files(self, tmp_path, runs):
        paths = []
        for n, run in enumerate(runs):
            path = tmp_path / "runs" / "{}.json".format(n)
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(run), encoding="utf-8")
            paths.append(str(path))
        return paths

    def test_init_add_check_verify_and_merge_agree(self, chain, tmp_path, capsys):
        job, runs = str(tmp_path / "job.json"), self._files(tmp_path, chain)
        assert rc._cli(["--job", job, "--job-init", "--doc-id", "C-1"]) == 0
        assert rc._cli(["--job", job, "--job-init"]) == 1  # never overwritten
        assert rc._cli(["--job", job, "--job-add"] + runs[:2]) == 0
        before = tmp_path / "before.json"
        before.write_text(open(job, encoding="utf-8").read(), encoding="utf-8")
        assert rc._cli(["--job", job, "--job-add"] + runs[2:]) == 0
        assert rc._cli(["--job", job, "--job-check"]) == 0
        assert rc._cli(["--job", job, "--job-check", "--before", str(before), "--service", "ocr-postprocess"]) == 1
        assert rc._cli(["--job", job, "--job-verify", "--expect", "nlp-enrich"]) == 0
        assert rc._cli(["--merge"] + runs + ["--doc-id", "C-1", "--out-dir", str(tmp_path / "out")]) == 0
        assert (tmp_path / "out" / "job" / rc.METADATA_FILENAME).read_text(encoding="utf-8") == open(job, encoding="utf-8").read()
        assert rc._cli(["--merge", "--job", job, "--out-dir", str(tmp_path / "out2"), "--views", "paradata"]) == 0
        assert not (tmp_path / "out2" / "job").exists()

    def test_a_hand_edit_or_a_broken_chain_exits_1_with_the_problems_on_stderr(self, chain, tmp_path, capsys):
        job, runs = str(tmp_path / "job.json"), self._files(tmp_path, chain)
        assert rc._cli(["--job", job, "--job-add"] + runs) == 0
        text = open(job, encoding="utf-8").read()
        edited = text.replace("atrium-ocr-postprocess run", "atrium-ocr-postprocess job", 1)
        assert edited != text
        open(job, "w", encoding="utf-8").write(edited)
        capsys.readouterr()
        assert rc._cli(["--job", job, "--job-check"]) == 1
        assert "not the rendering of its blocks" in capsys.readouterr().err
        store = tmp_path / "stored.json"
        store.write_bytes(b"not the record any step wrote")
        assert rc._cli(["--merge"] + runs + ["--store", "{}={}".format(_RECORD, store), "--out-dir", str(tmp_path / "o")]) == 1
        assert "written by no step" in capsys.readouterr().err
        assert not (tmp_path / "o").exists()  # fail-fast: nothing written

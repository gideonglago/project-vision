# EarthArXiv submission — prepared fields

EarthArXiv runs on OSF Preprints, so submission requires an OSF account and must be
completed by the author. Everything the form asks for is below, ready to paste.

**Upload:** `docs/paper/vision_report.pdf` (18 pp, 1.9 MB)

---

## Title

Locating the Anthropogenic Drivers of Urban Flooding from Centimetre-Resolution Aerial
Imagery: A Reproducible Open-Data Pipeline for the Odaw Basin, Accra

## Authors

Gideon Glago — sole author. Affiliation: **Independent researcher**.
Correspondence: **glagoegideon@gmail.com**. The coversheet on page 1 of the PDF
already carries all three, as EarthArXiv's moderation policy requires.

Optional: link an ORCID (free, orcid.org, five minutes). It makes the preprint
permanently findable under your name and costs nothing.

## Abstract

Plain-text copy: see `abstract.txt` note below, or lift §Abstract from the PDF.
410 words. If the form imposes a limit (OSF does not, but some mirrors do), cut the
fourth and fifth results and the negative-results sentence first.

## Discipline / subject

Primary: **Physical Sciences and Mathematics › Earth Sciences › Hydrology**
Secondary, if multiple are allowed: **Environmental Sciences**, and
**Physical Sciences and Mathematics › Computer Sciences › Artificial Intelligence
and Robotics** — the paper is as much a machine-learning methods contribution as a
hydrology one, and the second tag is what makes it findable by that audience.

## Keywords

urban flooding; Accra; Odaw; informal settlements; semantic segmentation; U-Net;
label noise; height above nearest drainage; Manning equation; drainage capacity;
OpenStreetMap; Google Open Buildings; open data; reproducibility; negative results

## Licence

**CC-BY 4.0** — consistent with the code (MIT) and with the upstream data licences
already declared in Table 1. Note that FABDEM is CC-BY-NC-SA; the paper reports
results derived from it rather than redistributing it, which is why the report itself
can be CC-BY. If you would rather avoid the question entirely, CC-BY-NC-SA also works
and costs nothing here.

## Conflict of interest

None.

## Data and code availability

All code, analysis outputs and figures: https://github.com/osamabinIaggin/project-vision
Input data are openly licensed third-party products, acquired by scripted steps and
not redistributed; provenance is in Table 1 of the paper.

## Preprint DOI / published version

Leave blank. This is not under review anywhere.

---

## Before you press submit — four checks

1. **AI-assistance disclosure.** Check EarthArXiv's and OSF's current policy at the
   point of submission. Many venues now require a statement; this is a venue rule
   rather than a style preference, so it is worth two minutes of reading rather than
   a surprise afterwards.

2. **There is no related-work section.** All nine references are methodological
   primitives — Manning, U-Net, ResNet, HAND — and none engages the literature on
   informal-settlement mapping, West African urban flooding, or learning under label
   noise. This is acceptable for a preprint and is the single thing that would
   prevent a journal from sending it out for review. Worth adding before any journal
   submission; not worth blocking the preprint over.

3. **Consensus verification is not positioned against prior art.** There is an
   established literature on learning with noisy labels (confident learning,
   co-teaching, and related). The method here may still be a contribution in this
   application, but the first reader who knows that field will ask. Add a paragraph
   when you write the journal version.

4. **A preprint is public and permanent.** EarthArXiv posts a DOI and does not
   delete; withdrawal leaves a tombstone. Read the PDF end to end once more before
   uploading — not because anything is known to be wrong, but because this is the
   version that gets cited.

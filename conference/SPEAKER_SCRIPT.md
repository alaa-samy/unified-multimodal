# ICCTA Presentation — Speaker Script (English / العربية)

Deck: `ICCTA_presentation_v2.pptx` — 13 slides, ~10-minute talk (~45 s per slide).
The same script is embedded in the pptx as speaker notes (visible in PowerPoint Presenter View).

## Slide 1 — Title
**EN:** Good morning. I am Alaa Samy from Alexandria University. Today I present MULTIVIEW — my MSc work: a unified multimodal architecture for e-commerce product discovery. One search box that accepts text, a photo, and voice — with 3D/AR preview and full checkout. I will cover the problem, the idea, the implementation, and results from a 15-participant user study.

**AR:** صباح الخير. أنا علاء سامي من جامعة الإسكندرية. سأعرض اليوم MULTIVIEW — عمل رسالة الماجستير: بنية موحّدة متعددة الوسائط لاكتشاف المنتجات في التجارة الإلكترونية. مربع بحث واحد يقبل النص والصورة والصوت معًا، مع معاينة ثلاثية الأبعاد/واقع معزز وإتمام الشراء. سأستعرض المشكلة، والفكرة، والتنفيذ، ونتائج دراسة مع 15 مشاركًا.

## Slide 2 — Introduction
**EN:** Buying furniture is a visual and contextual decision — a photo plus one sentence says more than any keyword list. Yet storefronts still rely on a single keyword box. Meanwhile the AI building blocks have matured: CLIP aligns text and images, Whisper transcribes speech, LLaVA understands photos. The missing piece is not capability — it is integration into one shopper journey.

**AR:** شراء الأثاث قرار بصري وسياقي — صورة مع جملة واحدة توصل المعنى أكثر من أي كلمات مفتاحية. لكن المتاجر ما زالت تعتمد على مربع بحث نصي واحد. في المقابل، تقنيات الذكاء الاصطناعي متعدد الوسائط نضجت: CLIP يوحّد النص والصورة، وWhisper يحوّل الكلام لنص، وLLaVA يفهم الصور. الناقص ليس القدرة بل التكامل في رحلة تسوق واحدة.

## Slide 3 — Research Problem
**EN:** The problem: keyword search fails on visual intent, and the tools that do exist — visual search, voice assistants, AR — are isolated in separate flows. The result is a fragmented journey, most acute in furniture. Here is the intent that breaks keyword search: a photo of a nightstand plus "but I want it in black". No catalog vocabulary, two modalities, one goal. No deployed framework unifies all of this in one workflow — that is the gap.

**AR:** المشكلة: البحث بالكلمات المفتاحية يفشل مع النية البصرية، والأدوات الموجودة — البحث بالصورة، والمساعد الصوتي، والواقع المعزز — منفصلة في مسارات مختلفة، فتأتي رحلة تسوق مجزأة، والأثر أشد في الأثاث. هذه هي النية التي تُسقط البحث النصي: صورة كومودينو مع «لكن أريده باللون الأسود» — بلا مفردات في الكتالوج ووسيطتان هدف واحد. لا يوجد إطار منشور يوحّد كل هذا في مسار واحد — وهذه هي الفجوة.

## Slide 4 — Objectives
**EN:** Four objectives. O1: accept text, image and voice in any combination in one query. O2: keep attribute intent — colour and category — intact across modalities during ranking. O3: deliver a deployed artifact, a full storefront with 3D/AR and checkout — not a lab prototype. O4: evaluate at multiple levels — against published baselines and with real users.

**AR:** أربعة أهداف: الأول، قبول النص والصورة والصوت بأي تركيبة في استعلام واحد. الثاني، الحفاظ على نية السمات — اللون والفئة — عبر الوسائط أثناء الترتيب. الثالث، تسليم نظام منشور بالكامل بواجهة متجر مع ثلاثي الأبعاد والواقع المعزز وإتمام الشراء — وليس نموذجًا مخبريًا. الرابع، التقييم على مستويات متعددة: مقارنة مع أنظمة منشورة ودراسة مع مستخدمين حقيقيين.

## Slide 5 — Related Work & the Gap
**EN:** Quickly, the literature. Foundation models evolved from LLMs to multimodal LLMs like LLaVA. In retrieval, MegaPairs achieved state-of-the-art universal multimodal retrieval — but it is a research model without a storefront. eCeLLM and Shopping MMLU bring LLM intelligence to shopping tasks — text-only. And voice and AR are each studied separately. Across all of this, the modalities are always isolated. No work integrates them into one deployed workflow. That is where MULTIVIEW sits.

**AR:** في الأدبيات باختصار: تطورت النماذج من نماذج اللغة إلى نماذج متعددة الوسائط مثل LLaVA. في الاسترجاع، حقق MegaPairs أفضل نتيجة عالمية لكنه نموذج بحثي بلا واجهة متجر. وeCeLLM وShopping MMLU أضفا ذكاء نماذج اللغة لمهام التسوق — نصيًا فقط. أما الصوت والواقع المعزز فيُدرسان كلٌّ على حدة. عبر كل ذلك تبقى الوسائط معزولة؛ لا عمل يدمجها في مسار منشور واحد — وهنا يقع MULTIVIEW.

## Slide 6 — The MULTIVIEW Idea (architecture)
**EN:** This is the system. The shopper enters text, a photo, voice — any combination, one query. An understanding layer transcribes speech with Whisper and, when only a photo is given, LLaVA extracts category, colour and material. CLIP encodes text and images into one space, FAISS retrieves candidates, and the attribute-aware fusion ranks them. Results flow into a full storefront: product page, 3D/AR viewer, cart, checkout. The index covers 10,069 Pix3D products with 390 GLB models.

**AR:** هذه هي المنظومة: المستخدم يُدخل نصًا أو صورة أو صوتًا — بأي تركيبة في استعلام واحد. طبقة الفهم تنسخ الكلام بـ Whisper، وعند إعطاء صورة فقط يستخرج LLaVA الفئة واللون والخامة. ثم يرمّز CLIP النص والصورة في فضاء واحد، ويسترجع FAISS المرشحين، ويرتبهم اندماج واعٍ بالسمات. النتائج تدخل متجرًا كاملًا: صفحة المنتج، العارض ثلاثي الأبعاد، السلة، والدفع. الفهرس يغطي 10,069 منتجًا من Pix3D مع 390 نموذج GLB.

## Slide 7 — Ranking Core
**EN:** The ranking core. Each modality is searched separately, then the z-normalised scores are fused: alpha times text plus one-minus-alpha times image, and alpha adapts when the query carries attributes. Colour intelligence maps 13 colour families with aliases — burgundy becomes red, navy becomes blue — and scores them against per-product colour histograms. The photo's nearest neighbours vote on the category. And guards — spell guard, Whisper noise rejection, deterministic fallback — keep the search alive.

**AR:** نواة الترتيب: يُبحث كل وسيط على حدة، ثم تُدمج الدرجات بعد توحيدها إحصائيًا: ألفا مضروبًا في تشابه النص زائد واحد ناقص ألفا لتشابه الصورة، وترتفع قيمة ألفا عندما يحمل الاستعلام سمات. وذكاء اللون يربط 13 عائلة لونية مع مرادفاتها — عنابي تعني أحمر، وكحلي تعني أزرق — ويقارنها بالرسوم اللونية لكل منتج. وجيران الصورة الأقرب يصوتون على الفئة. وحواجز الحماية — تصحيح الإملاء ورفض الضوضاء والبديل الحتمي — تُبقي البحث عاملًا دائمًا.

## Slide 8 — AI Extensions
**EN:** On top of the core: voice via Whisper with furniture-vocabulary prompts and noise guards; a vision-language layer where a photo-only query is interpreted by a local LLaVA model and fed back into the ranker; and a generative loop — describe an imaginary product, generate its image, and search the real catalog with it. Everything is pluggable and off by default: the search never fails because an AI layer did.

**AR:** فوق النواة: الصوت عبر Whisper مع تلميحات بمفردات الأثاث وحواجز ضوضاء؛ وطبقة فهم بصري-لغوي تفسر الاستعلام المصوّري بنموذج LLaVA محلي وتغذي النتيجة إلى المُرتب؛ وحلقة توليدية — تصف منتجًا متخيلًا، تُولَّد صورته، ثم يُبحث بها الكتالوج الحقيقي. كل هذه الطبقات قابلة للفصل ومطفأة افتراضيًا: البحث لا يفشل أبدًا بسبب فشل إحداها.

## Slide 9 — Implementation
**EN:** Implementation, end to end. Pix3D: 10,069 images across 9 furniture categories. A seven-stage preprocessing pipeline produces images, colour data, names and metadata; 390 models converted to GLB for AR. CLIP ViT-L/14 embeddings in a FAISS index behind a FastAPI ranking core, a Next.js 15 storefront with a WebXR AR viewer, deployed on Modal serverless GPU with Vercel edge — reproducible on a free tier.

**AR:** التنفيذ من البداية للنهاية: بيانات Pix3D بعشرة آلاف وتسعة وستين صورة في تسع فئات أثاث. خط معالجة من سبع مراحل يُنتج الصور وبيانات الألوان والأسماء، مع تحويل 390 نموذجًا إلى صيغة GLB للواقع المعزز. وتمثيلات CLIP ViT-L/14 في فهرس FAISS خلف نواة ترتيب FastAPI، وواجهة Next.js 15 مع عارض WebXR، ومنشور على Modal وVercel — قابل للتكرار بطبقة مجانية.

## Slide 10 — Evaluation Design
**EN:** For evaluation we built a dedicated testbed, because comparing systems through different UIs is unreliable. One 471-product ABO catalog, three Modal microservices — MULTIVIEW, UniIR, SpeechCLIP — same storefront, same queries, swapped provider. Baselines kept paper-faithful: no attribute boosts. Then a user study: 15 participants, seven tasks per system — three structured text tasks and four multimodal tasks covering image+voice, voice, text+image, and all three.

**AR:** للتقييم بنينا منصة اختبار مخصصة، لأن المقارنة عبر واجهات مختلفة غير موثوقة: كتالوج واحد من 471 منتجًا، وثلاث خدمات — MULTIVIEW وUniIR وSpeechCLIP — بنفس الواجهة ونفس الاستعلامات مع تبديل المزود فقط، والأنظمة المرجعية بأصالتها العلمية دون أي تعزيز للسمات. ثم دراسة مستخدمين: 15 مشاركًا وسبع مهام لكل نظام — ثلاث مهام نصية وأربع متعددة الوسائط تغطي صورة+صوت، صوت، نص+صورة، والثلاثة معًا.

## Slide 11 — Results: Task Success
**EN:** Task results. MULTIVIEW achieved 94 percent full success over 105 tasks with zero outright failures. The UniIR baseline reached 90 percent on its supported text and image tasks — but voice is entirely unsupported, 45 tasks never started. SpeechCLIP managed only 7 percent on the image-plus-voice task. And on the signature query — photo plus "but I want it in black" — MULTIVIEW: 80 percent, best baseline: 7 percent.

**AR:** نتائج المهام: حقق MULTIVIEW نسبة نجاح كامل 94٪ على 105 مهام دون أي فشل تام. أما UniIR فبلغ 90٪ في مهامه النصية والبصرية المدعومة — لكنه لا يدعم الصوت إطلاقًا فلم تبدأ 45 مهمة. وSpeechCLIP لم يتجاوز 7٪ في مهمة الصورة مع الصوت. وفي الاستعلام المميز — صورة مع «لكن أريده بالأسود» — نجاح MULTIVIEW بلغ 80٪ مقابل 7٪ لأفضل نظام مرجعي.

## Slide 12 — Results: Usability & Compatibility
**EN:** From the questionnaire: SUS score 69.3, above the 68 industry benchmark. The highest-rated items are the 3D/AR judgement ones at 4.27, and users agreed the multimodal style fits how they describe furniture at 4.13. On compatibility: AR worked for 7 of 15 participants, who rated it 4.29; the 6 failures are a GLB device-support gap, not a ranking failure — and they define our future-work list.

**AR:** من الاستبيان: درجة SUS بلغت 69.3 أي فوق المعيار الصناعي البالغ 68. وأعلى البنود تقييمًا كانت بنود الحكم بالعرض ثلاثي الأبعاد والواقع المعزز عند 4.27، وأجمع المستخدمون على أن الأسلوب متعدد الوسائط يوافق طريقة وصفهم للأثاث بتقييم 4.13. أما التوافق: عمل الواقع المعزز لدى 7 من 15 مشاركًا قيّموه 4.29، وإخفاقات الستة سببها دعم الأجهزة لصيغة GLB وليس خللًا في الترتيب — وهي التي تحدد قائمة أعمالنا القادمة.

## Slide 13 — Conclusion
**EN:** To conclude: MULTIVIEW shows unified multimodal discovery is practical today. We contribute the framework, a deployed 10K-product artifact, a fair comparative testbed, and robustness validated in live use. Evidence: 94 percent task success, SUS above benchmark, and users accepting the interaction model. Future work: native iOS AR via USDZ, the VLM layer as a fourth bridge, and domain fine-tuning. The takeaway: unified multimodal discovery succeeds when AI layers are additive, guarded, and degrade gracefully. Thank you.

**AR:** الخلاصة: يُظهر MULTIVIEW أن اكتشاف المنتجات الموحّد متعدد الوسائط عملي اليوم. مساهماتنا: الإطار الموحّد، ونظام منشور بعشرة آلاف منتج، ومنصة مقارنة عادلة، وآليات متانة مُتحقق منها عمليًا. والدليل: نجاح 94٪ في المهام، ودرجة SUS فوق المعيار، وقبول المستخدمين لنموذج التفاعل. الأعمال القادمة: واقع معزز أصلي على iOS بصيغة USDZ، وطبقة الفهم البصري كجسر رابع، والضبط الدقيق على بيانات المجال. الرسالة الأخيرة: ينجح هذا التكامل عندما تكون طبقات الذكاء الاصطناعي مضافة بحذر وتتحلل بسلاسة. شكرًا لحسن استماعكم.

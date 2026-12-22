"""Strict response shapes for AI stages."""
def obj(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}

STRING = {'type':'string'}
STRINGS = {'type':'array','items':STRING}
PRODUCT_NAME = obj({'product_name':STRING})
ANALYSIS = obj({
    'product_type': STRING,
    'reviewed_files': STRINGS,
    'observed_facts': STRINGS,
    'inscriptions': {'type':'array','items':obj({'source_file':STRING,'transcription':STRING,'interpretation':STRING,'confidence':STRING})},
    'date':obj({'value':STRING,'status':{'type':'string','enum':['Confirmed','Estimated','Uncertain','Conflicting']},'evidence':STRING}),
    'best_interpretation':STRING,
    'alternatives':STRINGS,
    'important_uncertainties':STRINGS,
    'central_visual_hook':STRING,
})
LISTING = obj({
    'title':STRING,'full_description':STRING,
    'tags':{'type':'array','items':STRING},
    'story_headline':STRING,'story_body':STRING,
    'story_emphasis':{'type':'array','items':STRING},
    'tag_review':{'type':'array','items':obj({'tag':STRING,'relevance_and_buyer_intent':STRING,'distinct_search_angle':STRING})},
    'editorial_review':STRING,
})

JUSTDOIT_FIELDS = {
    'story_headline':('story_headline',),
    'story_body':('story_body',),
    'story_emphasis':('story_emphasis',),
    'full_description':('full_description',),
    'product_name':('product_name',),
    'title':('title',),
    'tags':('tags','tag_review'),
}
JUSTDOIT_REVISION = obj({
    'requested_fields':{'type':'array','items':{'type':'string','enum':list(JUSTDOIT_FIELDS)}},
    'replacements':obj({
        field:(LISTING['properties'] | PRODUCT_NAME['properties'])[field]
        for fields in JUSTDOIT_FIELDS.values() for field in fields
    }),
})

from langchain_community.document_loaders import CSVLoader
# isme bhi mtn aur laoding mein bhi lazy_load laga sakte ho
loader = CSVLoader(file_path='LANGCHAIN-DOCUMENT-LOADER/Social_Network_Ads.csv')
doc=loader.load()

print(len(doc))
print(doc[5].page_content)
print(doc[0].metadata)
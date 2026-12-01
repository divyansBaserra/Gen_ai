from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader
# root ki first pdf hi pick karta h if glob is *.pdf
# if book ke andar ki file chahiye to glob is */*.pdf 
loader = DirectoryLoader(
    path = 'LANGCHAIN-DOCUMENT-LOADER',
    glob = '*/*.pdf',
    loader_cls = PyPDFLoader,
)
#  if files are more in number, when using directory laod it takes time to laod all the files ,
#  so then we can use lazy loading to load the files one by one when needed, instead of loading all the files at once.
doc = loader.lazy_load  ()
# doc = loader.load()

for document in doc:
    print(document.metadata)

# print(len(doc))
# print(doc[5].page_content)
# print(doc[5].metadata)

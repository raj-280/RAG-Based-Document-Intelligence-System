"""
ingestion/ — Document loading and processing pipeline.

Load order:
    PDFLoader / ExcelLoader  → raw Document objects (one per page / sheet)
    DocumentProcessor        → routes files to the correct loader
    HierarchicalChunker      → splits Documents into L1/L2/L3 Chunk tree
"""

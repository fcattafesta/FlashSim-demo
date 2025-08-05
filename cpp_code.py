import ROOT


def generate_scalar_buffer(name, n_output_columns):
    cpp_code = f"""
    #include <iostream>
    namespace FlashSim {{
        class OutputBufferScalar{name} {{
        public:
            OutputBufferScalar{name}() : buffer(NULL), rdf_offset(0) {{}}
            
            void set_buffer(float *buffer) {{
                this->buffer = buffer;
            }}
            
            void set_rdf_offset(ULong64_t rdf_offset) {{
                this->rdf_offset = rdf_offset;
            }}
            
            template <class T>
            T get(int rdfentry_, int j) {{
                return this->buffer[(rdfentry_ - rdf_offset) * {n_output_columns} + j];
            }}
            
        private:
            float *buffer;
            ULong64_t rdf_offset;
       }};
        
        OutputBufferScalar{name} buffer{name};
    }}
    """
    ROOT.gInterpreter.ProcessLine(cpp_code)
    return eval(f"ROOT.FlashSim.buffer{name}")


def generate_vector_buffer(name, n_output_columns):
    cpp_code = f"""
    #include <iostream>
    #include <ROOT/RVec.hxx>

    namespace FlashSim {{
        using ROOT::VecOps::RVec;
        
        class OutputBufferVector{name} {{
        public:
            OutputBufferVector{name}() : buffer(NULL), offsets(NULL), rdf_offset(0) {{}}
            
            void set_buffer(float *buffer) {{
                this->buffer = buffer;
            }}
            
            void set_offsets(void *o) {{
                offsets = (Long64_t *)o;
            }}
            
            void set_rdf_offset(ULong64_t o) {{
                rdf_offset = o;
            }}

            // Get as RVect
            template <class T>
            T get(int rdfentry_, int j) {{
                T v;
                if (offsets == NULL) return v;
                for (Long64_t i = offsets[rdfentry_ - rdf_offset]; 
                     i < offsets[rdfentry_ - rdf_offset + 1]; i++) {{
                    v.push_back(this->buffer[i * {n_output_columns} + j]);
                }}
                return v;
            }}
            
        private:
            float *buffer;
            Long64_t *offsets;
            ULong64_t rdf_offset;
       }};
        
        OutputBufferVector{name} buffer{name};
    }}
    """
    ROOT.gInterpreter.ProcessLine(cpp_code)
    return eval(f"ROOT.FlashSim.buffer{name}")


def generate_scalar_extractor(n_columns, types, name):
    try:
        extractor = eval(f"ROOT.extractor{n_columns}{name}")
    except AttributeError:
        # Generate function parameters
        params = ", ".join([f"{types[x]} f{x}" for x in range(n_columns)])
        # Generate buffer assignments
        assignments = "\n".join(
            [f"                    this->buffer[pos * {n_columns} + {x}] = f{x};" for x in range(n_columns)]
        )

        cpp_code = f"""
        namespace FlashSim {{
            class extractor{n_columns}{name} {{
            public:
                extractor{n_columns}{name}() : buffer(NULL), pos(0) {{}}
                
                void reset() {{
                    pos = 0;
                }}
                
                void set_buffer(float *buffer) {{
                    this->buffer = buffer;
                }}
                
                void operator()(ULong64_t entry, {params}) {{
{assignments}
                    pos++;
                }}
                
            private:
                float *buffer;
                ULong64_t pos;
            }};
        }}
        """
        ROOT.gInterpreter.ProcessLine(cpp_code)
        extractor = eval(f"ROOT.FlashSim.extractor{n_columns}{name}")
    return extractor()


def generate_vector_extractor(n_columns, types, name):
    try:
        extractor = eval(f"ROOT.vector_extractor{n_columns}{name}")
    except AttributeError:
        # Generate function parameters
        params = ", ".join([f"const {types[x]} &f{x}" for x in range(n_columns)])
        # Generate buffer assignments
        assignments = "\n".join(
            [f"                        this->buffer[pos * {n_columns} + {x}] = f{x}[i];" for x in range(n_columns)]
        )

        cpp_code = f"""
        #include <ROOT/RVec.hxx>
        namespace FlashSim {{
            using ROOT::VecOps::RVec;
            
            class vector_extractor{n_columns}{name} {{
            public:
                vector_extractor{n_columns}{name}() : buffer(NULL), pos(0), lpos(0) {{}}
                
                void set_buffer(float *buffer) {{
                    this->buffer = buffer;
                }}
                
                void reset() {{
                    pos = 0;
                    lpos = 0;
                }}
                
                void set_lengths(int *lengths) {{
                    this->lengths = lengths;
                }}
                
                void operator()(ULong64_t entry, {params}) {{
                    this->lengths[lpos] = f0.size();
                    for (int i = 0; i < this->lengths[lpos]; i++) {{
{assignments}
                        pos++;
                    }}
                    lpos++;
                }}
                
            private:
                float *buffer;
                int *lengths;
                ULong64_t pos;
                ULong64_t lpos;
            }};
        }}
        """
        ROOT.gInterpreter.ProcessLine(cpp_code)
        extractor = eval(f"ROOT.FlashSim.vector_extractor{n_columns}{name}")
    return extractor()


def generate_writer(name, columns):
    # Generate struct members
    struct_members = "\n".join([f"        {col[1]} {col[0]};" for col in columns])
    # Generate branch declarations
    branch_declarations = "\n".join(
        [f'            outTree->Branch("{col[0]}", &(theBuffers{name}.{col[0]}));' for col in columns]
    )
    # Generate function parameters
    function_params = ", ".join([f"{col[1]} c{i}" for i, col in enumerate(columns)])
    # Generate assignments
    assignments = "\n".join([f"            theBuffers{name}.{columns[x][0]} = c{x};" for x in range(len(columns))])

    cpp_code = f"""
    #include "TFile.h"
    #include "TTree.h"
    #include <ROOT/RVec.hxx>
    
    namespace FlashSim {{
        using ROOT::VecOps::RVec;

        struct outbuffers{name} {{
{struct_members}
        }};
        
        outbuffers{name} theBuffers{name};

        class writer{name} {{
        public:
            writer{name}() : outTree(NULL) {{}}
            
            void set_tree(TTree *tree) {{
                outTree = tree;
{branch_declarations}
            }}
            
            void operator()({function_params}) {{
{assignments}
                outTree->Fill();
            }}
            
        private:
            TTree *outTree;
        }};
    }}
    """
    ROOT.gInterpreter.ProcessLine(cpp_code)
    writer = eval(f"ROOT.FlashSim.writer{name}")
    return writer()

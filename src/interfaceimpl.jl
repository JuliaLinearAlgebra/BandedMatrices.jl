

##
# Sparse BroadcastStyle
##

for Typ in (:Diagonal, :SymTridiagonal, :Tridiagonal, :Bidiagonal, :OffDiagonal)
    @eval begin
        BroadcastStyle(::StructuredMatrixStyle{<:$Typ}, ::BandedStyle) =
            BandedStyle()
        BroadcastStyle(::BandedStyle, ::StructuredMatrixStyle{<:$Typ}) =
            BandedStyle()
    end
end

# Here we implement the banded matrix interface for some key examples
isbanded(::Zeros) = true
bandwidths(::Zeros) = (-40320,-40320) # 40320 == prod(1:8), used for special cases involving gcd
inbands_getindex(::Zeros{T}, k::Integer, j::Integer) where T = zero(T)

isbanded(::RectDiagonal) = true
bandwidths(::RectDiagonal) = (0,0)
inbands_getindex(E::RectDiagonal, k::Integer, j::Integer) = E.diag[k]

isbanded(::Diagonal) = true
bandwidths(::Diagonal) = (0,0)
inbands_getindex(D::Diagonal, k::Integer, j::Integer) = D.diag[k]
inbands_setindex!(D::Diagonal, v, k::Integer, j::Integer) = (D.diag[k] = v)
function bandeddata(D::Union{Diagonal, Transpose{<:Any, <:Diagonal}, Adjoint{<:Any,<:Diagonal}})
    permutedims(diagonaldata(D))
end

#TODO: PermutedDimsArray(bandeddata(parent(Ac)), (2, 1))
bandedrowsdata(Ac::Transpose{<:Number}) = Transpose(bandeddata(parent(Ac)))
bandedrowsdata(Ac::Adjoint{<:Real}) = Transpose(bandeddata(parent(Ac)))
bandedrowsdata(V::SubArray{<:Number}) = Transpose(bandeddata(view(parent(parent(V)), reverse(parentindices(V))...)))

# OffDiagonal, and views of Diagonal/OffDiagonal by unit ranges, are supported on a single band
function bandwidths(::OffDiagonalLayout, A)
    b = offdiagonalindex(A)
    m,n = size(A)
    if -b ≥ m || b ≥ n
        (-720, -720) # empty
    else
        (-b, b)
    end
end
inbands_getindex(A::OffDiagonal, k::Integer, j::Integer) = A.band[min(k,j)]
inbands_setindex!(A::OffDiagonal, v, k::Integer, j::Integer) = (A.band[min(k,j)] = v)

isbanded(::Bidiagonal) = true
bandwidths(A::Bidiagonal) = A.uplo == 'U' ? (0,1) : (1,0)

sublayout(::BidiagonalLayout, ::Type{<:Tuple{AbstractUnitRange{Int},AbstractUnitRange{Int}}}) =
    BandedLayout()


isbanded(::SymTridiagonal) = true
bandwidths(::SymTridiagonal) = (1,1)
inbands_getindex(J::SymTridiagonal, k::Integer, j::Integer) =
    k == j ? J.dv[k] : J.ev[min(k,j)]
inbands_setindex!(J::SymTridiagonal, v, k::Integer, j::Integer) =
    k == j ? (J.dv[k] = v) : (J.ev[min(k,j)] = v)

isbanded(::Tridiagonal) = true
bandwidths(::Tridiagonal) = (1,1)

sublayout(::AbstractTridiagonalLayout, ::Type{<:Tuple{AbstractUnitRange{Int},AbstractUnitRange{Int}}}) =
    BandedLayout()

#Implement bandwidths for OneElement structure
function bandwidths(o::OneElementVector)
    k = FillArrays.nzind(o)[1] # index of non-zero
    n = length(o)
    if k > n || k < 1
        bandwidths(Zeros(o))
    else
        (k-1, 1-k)
    end
end

function bandwidths(o::OneElementMatrix)
    n,m = size(o)
    k,j = Tuple(FillArrays.nzind(o))  # indices of non-zero entries
    if k > n || j > m || k < 1 || j < 1
        bandwidths(Zeros(o))
    else
        (k-j,j-k)
    end
end

###
# rot180
###

function rot180(A::AbstractBandedMatrix)
    m,n = size(A)
    sh = m-n
    l,u = bandwidths(A)
    _BandedMatrix(bandeddata(A)[end:-1:1,end:-1:1], m, u+sh,l-sh)
end

# Reversing both dimensions is rot180, which stays banded. Reversing only one
# gives an anti-banded matrix, so that is returned as a dense Matrix.
Base.reverse(A::BandedMatrix; dims=:) = _reverses_rows_and_cols(dims) ? rot180(A) : reverse(Matrix(A); dims)
_reverses_rows_and_cols(::Colon) = true
_reverses_rows_and_cols(dims) = 1 in dims && 2 in dims

for MT in (:Diagonal, :SymTridiagonal, :Tridiagonal, :Bidiagonal)
    @eval getindex(D::$MT{T,<:AbstractFill{T,1}}, b::Band) where {T<:Number} = diag(D, b.i)
end

function getindex(D::Diagonal{T,V}, b::Band) where {T,V}
    iszero(b.i) && return copy(D.diag)
    convert(V, Zeros{T}(size(D,1)-abs(b.i)))
end

function getindex(D::Tridiagonal{T,V}, b::Band) where {T,V}
    b.i == -1 && return copy(D.dl)
    iszero(b.i) && return copy(D.d)
    b.i == 1 && return copy(D.du)
    convert(V, Zeros{T}(size(D,1)-abs(b.i)))
end

function getindex(D::SymTridiagonal{T,V}, b::Band) where {T,V}
    iszero(b.i) && return copy(D.dv)
    abs(b.i) == 1 && return copy(D.ev)
    convert(V, Zeros{T}(size(D,1)-abs(b.i)))
end

function getindex(D::Bidiagonal{T,V}, b::Band) where {T,V}
    iszero(b.i) && return copy(D.dv)
    D.uplo == 'L' && b.i == -1 && return copy(D.ev)
    D.uplo == 'U' && b.i == 1 && return copy(D.ev)
    convert(V, Zeros{T}(size(D,1)-abs(b.i)))
end


function Base.typed_hvcat(::Type{T}, rows::Tuple{Vararg{Int}}, first::BandedMatrix,
                         rest::Vararg{Union{BandedMatrix,ZerosMatrix},N}) where {T<:Number,N}
    blocks = (first, rest...)
    sum(rows) == length(blocks) || throw(ArgumentError("argument count does not match block rows"))
    all(>(0), rows) || throw(ArgumentError("block rows must be nonempty"))
    nr, nc = 0, sum(size(blocks[k], 2) for k in 1:rows[1])
    l, u = -nc, typemin(Int)
    k = 1
    for (r, count) in enumerate(rows)
        height = size(blocks[k], 1)
        width = 0
        for j in 1:count
            A = blocks[k]
            m, n = size(A)
            m == height || throw(DimensionMismatch("mismatched height in block row $r"))
            if A isa BandedMatrix && m > 0 && n > 0
                # Shift the block's valid diagonal offsets into the output.
                al, au = bandwidths(A)
                lo, hi = max(-al, 1-m), min(au, n-1)
                if lo <= hi
                    l = max(l, nr-width-lo)
                    u = max(u, width-nr+hi)
                end
            end
            width += n
            k += 1
        end
        width == nc || throw(DimensionMismatch("mismatched width in block row $r"))
        nr += height
    end

    bnds = u == typemin(Int) ? bandwidths(Zeros(1)) : (l,u)
    out = similar(first, T, nr, nc, bnds...)
    # The union may contain entries outside the nonzero blocks.
    fill!(bandeddata(out), zero(T))

    k = 1
    row = 0
    for count in rows
        height = size(blocks[k], 1)
        col = 0
        for j in 1:count
            A = blocks[k]
            if A isa BandedMatrix
                copyto!(view(out, row+1:row+height, col+1:col+size(A,2)), A)
            end
            col += size(A,2)
            k += 1
        end
        row += height
    end
    out
end

Base.vcat(x::Union{OneElement, ZerosMatrix, AdjOrTrans{<:Any,<:ZerosVector}, AbstractBandedMatrix}...) = vcat(BandedMatrix.(x)...)
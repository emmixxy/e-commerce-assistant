import { useState } from 'react'
import {
  Box,
  Button,
  FormControl,
  FormLabel,
  Input,
  VStack,
  Text,
  Table,
  Thead,
  Tbody,
  Tr,
  Th,
  Td,
  useToast,
} from '@chakra-ui/react'
import axios from 'axios'

const API_BASE_URL = 'http://localhost:5000'

// Matches API response from POST /product-recommendation
interface Product {
  id: string
  name: string
  description: string
  price: number
  category: string
  score?: number
}

const TextQueryPage = () => {
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [response, setResponse] = useState<string>('')
  const [products, setProducts] = useState<Product[]>([])
  const toast = useToast()

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!query.trim()) {
      toast({ title: 'Enter a search query', status: 'warning', duration: 3000, isClosable: true })
      return
    }
    setLoading(true)
    setResponse('')
    setProducts([])

    try {
      const formData = new FormData()
      formData.append('query', query.trim())

      const result = await axios.post(`${API_BASE_URL}/product-recommendation`, formData)
      setResponse(result.data.response ?? '')
      setProducts(Array.isArray(result.data.products) ? result.data.products : [])
      if (result.data.products?.length === 0 && result.data.response) {
        toast({ title: 'No products found', description: result.data.response, status: 'info', duration: 4000, isClosable: true })
      }
    } catch (err: unknown) {
      const msg = axios.isAxiosError(err) && err.response?.data?.response
        ? err.response.data.response
        : 'Failed to get recommendations. Is the backend running on http://localhost:5000?'
      toast({ title: 'Error', description: msg, status: 'error', duration: 5000, isClosable: true })
    } finally {
      setLoading(false)
    }
  }

  return (
    <VStack spacing={8} align="stretch">
      <Box bg="white" p={6} rounded="lg" shadow="sm">
        <form onSubmit={handleSubmit}>
          <FormControl>
            <FormLabel>What kind of product are you looking for?</FormLabel>
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g., I need a comfortable office chair with good back support"
              size="lg"
            />
          </FormControl>
          <Button
            mt={4}
            colorScheme="blue"
            type="submit"
            isLoading={loading}
            loadingText="Searching..."
            width="full"
          >
            Search Products
          </Button>
        </form>
      </Box>

      {response && (
        <Box bg="white" p={6} rounded="lg" shadow="sm">
          <Text fontSize="lg" mb={4}>
            {response}
          </Text>
        </Box>
      )}

      {products.length > 0 && (
        <Box bg="white" p={6} rounded="lg" shadow="sm" overflowX="auto">
          <Table variant="simple">
            <Thead>
              <Tr>
                <Th>Stock Code</Th>
                <Th>Product</Th>
                <Th isNumeric>Price</Th>
                <Th>Category</Th>
              </Tr>
            </Thead>
            <Tbody>
              {products.map((product) => (
                <Tr key={product.id}>
                  <Td>{product.id}</Td>
                  <Td>{product.name || product.description}</Td>
                  <Td isNumeric>${Number(product.price).toFixed(2)}</Td>
                  <Td>{product.category}</Td>
                </Tr>
              ))}
            </Tbody>
          </Table>
        </Box>
      )}
      {!loading && response && products.length === 0 && (
        <Box bg="white" p={6} rounded="lg" shadow="sm">
          <Text color="gray.600">No products to display for this query.</Text>
        </Box>
      )}
    </VStack>
  )
}

export default TextQueryPage 